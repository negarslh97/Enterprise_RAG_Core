"""
Context Assembler — ساخت Context نهایی برای LLM

این ماژول مسئول:
  ۱. بارگذاری محتوای chunk‌ها از DB (از روی chunk_id‌های retrieval)
  ۲. Deduplication — حذف chunk‌های تکراری یا بسیار مشابه
  ۳. Token Budget Management — اطمینان از اینکه context در window LLM جا می‌شود
  ۴. Citation Building — ساخت منابع برای ارجاع در پاسخ
  ۵. ساخت RetrievedContext نهایی

خروجی این ماژول مستقیماً به ILLMProvider.generate() می‌رود.
"""

from __future__ import annotations

import logging

from sqlalchemy.ext.asyncio import AsyncSession

from core.models.domain import Chunk, RetrievedContext, RetrievalSession
from storage.repositories.chunk_repository import ChunkRepository
from storage.repositories.doc_repository import DocumentRepository

logger = logging.getLogger(__name__)

# حداکثر توکن برای context (بافر برای prompt + پاسخ)
_DEFAULT_TOKEN_BUDGET = 3000

# آستانه شباهت برای deduplication (ratio طول مشترک)
_DEDUP_SIMILARITY_THRESHOLD = 0.85


class ContextAssembler:
    """
    Assembler برای ساخت RetrievedContext از RetrievalSession.

    جریان:
      RetrievalSession (chunk_ids + scores)
        ↓
      بارگذاری محتوای Chunk‌ها از DB
        ↓
      Deduplication
        ↓
      Token budget management
        ↓
      Citation extraction
        ↓
      RetrievedContext
    """

    def __init__(
        self,
        session: AsyncSession,
        token_budget: int = _DEFAULT_TOKEN_BUDGET,
    ) -> None:
        """
        Args:
            session:      AsyncSession دیتابیس
            token_budget: حداکثر توکن مجاز برای context
        """
        self._session = session
        self._token_budget = token_budget
        self._chunk_repo = ChunkRepository(session)
        self._doc_repo = DocumentRepository(session)

    async def assemble(
        self,
        retrieval_session: RetrievalSession,
        reranked_chunks: list[tuple[Chunk, float]] | None = None,
    ) -> RetrievedContext:
        """
        Context نهایی را از RetrievalSession می‌سازد.

        Args:
            retrieval_session: نتیجه retrieval با chunk_id‌ها
            reranked_chunks:   اگر reranker استفاده شده، chunks با scores جدید
                               در غیر این صورت از chunk_id‌های session بارگذاری می‌شود

        Returns:
            RetrievedContext آماده برای ارسال به LLM
        """
        # ─── مرحله ۱: گرفتن chunks با محتوا ───────────────────────────
        if reranked_chunks is not None:
            # chunks از reranker آمده‌اند — محتوا دارند
            chunks_with_scores = reranked_chunks
        else:
            # chunks را از DB بارگذاری می‌کنیم
            loaded_chunks = await self._chunk_repo.get_many_by_ids(
                chunk_ids=retrieval_session.retrieved_chunks,
                tenant_id=retrieval_session.tenant_id,
            )
            # score را از session متناظر می‌کنیم
            score_map = {
                cid: score
                for cid, score in zip(
                    retrieval_session.retrieved_chunks,
                    retrieval_session.scores,
                )
            }
            chunks_with_scores = [
                (chunk, score_map.get(chunk.chunk_id, 0.0))
                for chunk in loaded_chunks
            ]

        if not chunks_with_scores:
            logger.warning(
                "هیچ chunk‌ای برای assembly یافت نشد",
                extra={"session_id": retrieval_session.session_id},
            )
            return RetrievedContext(
                chunks=[], scores=[], sources=[], token_budget_used=0
            )

        # ─── مرحله ۲: Deduplication ────────────────────────────────────
        deduped = self._deduplicate(chunks_with_scores)

        # ─── مرحله ۳: Token budget management ─────────────────────────
        budgeted_chunks, budgeted_scores, tokens_used = self._apply_token_budget(
            deduped
        )

        # ─── مرحله ۴: Citation extraction ──────────────────────────────
        sources = await self._extract_sources(budgeted_chunks)

        logger.info(
            "Context assembly کامل شد",
            extra={
                "input_chunks": len(chunks_with_scores),
                "after_dedup": len(deduped),
                "final_chunks": len(budgeted_chunks),
                "tokens_used": tokens_used,
                "sources_count": len(sources),
            },
        )

        return RetrievedContext(
            chunks=budgeted_chunks,
            scores=budgeted_scores,
            sources=sources,
            token_budget_used=tokens_used,
        )

    async def assemble_from_chunks(
        self,
        chunks: list[Chunk],
        scores: list[float],
    ) -> RetrievedContext:
        """
        Context را مستقیماً از Chunk objects می‌سازد (بدون DB lookup).

        برای استفاده در تست‌ها و مواردی که chunks از قبل لود شده‌اند.
        """
        chunks_with_scores = list(zip(chunks, scores))
        deduped = self._deduplicate(chunks_with_scores)
        budgeted_chunks, budgeted_scores, tokens_used = self._apply_token_budget(deduped)
        sources = await self._extract_sources(budgeted_chunks)

        return RetrievedContext(
            chunks=budgeted_chunks,
            scores=budgeted_scores,
            sources=sources,
            token_budget_used=tokens_used,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _deduplicate(
        self,
        chunks_with_scores: list[tuple[Chunk, float]],
    ) -> list[tuple[Chunk, float]]:
        """
        Chunk‌های تکراری یا بسیار مشابه را حذف می‌کند.

        الگوریتم ساده: اگر دو chunk بیش از THRESHOLD کاراکتر مشترک داشتند،
        فقط اولی (با score بالاتر) نگه می‌داریم.

        این روش O(n²) است اما برای top_k ≤ 50 کاملاً قابل قبول است.
        """
        if len(chunks_with_scores) <= 1:
            return chunks_with_scores

        kept: list[tuple[Chunk, float]] = []
        seen_contents: list[str] = []

        for chunk, score in chunks_with_scores:
            content = chunk.content.strip()
            is_duplicate = False

            for seen in seen_contents:
                if self._is_similar(content, seen):
                    is_duplicate = True
                    break

            if not is_duplicate:
                kept.append((chunk, score))
                seen_contents.append(content)

        removed = len(chunks_with_scores) - len(kept)
        if removed > 0:
            logger.debug(f"Deduplication: {removed} chunk تکراری حذف شد")

        return kept

    @staticmethod
    def _is_similar(text1: str, text2: str) -> bool:
        """
        بررسی شباهت دو متن بر اساس overlap کاراکتری.

        از Jaccard similarity روی کلمات استفاده می‌کند.
        ساده اما برای deduplication کافی است.
        """
        if text1 == text2:
            return True

        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())

        if not words1 or not words2:
            return False

        intersection = words1 & words2
        union = words1 | words2

        jaccard = len(intersection) / len(union)
        return jaccard >= _DEDUP_SIMILARITY_THRESHOLD

    def _apply_token_budget(
        self,
        chunks_with_scores: list[tuple[Chunk, float]],
    ) -> tuple[list[Chunk], list[float], int]:
        """
        chunk‌هایی که در token budget جا می‌شوند را انتخاب می‌کند.

        chunk‌ها به ترتیب score اضافه می‌شوند تا budget پر شود.

        Returns:
            (selected_chunks, selected_scores, total_tokens)
        """
        selected_chunks: list[Chunk] = []
        selected_scores: list[float] = []
        total_tokens = 0

        for chunk, score in chunks_with_scores:
            chunk_tokens = self._estimate_tokens(chunk.content)

            if total_tokens + chunk_tokens > self._token_budget:
                # اگر budget پر شد متوقف می‌شویم
                if not selected_chunks:
                    # حداقل یک chunk را اضافه می‌کنیم حتی اگر از budget بزرگ‌تر باشد
                    selected_chunks.append(chunk)
                    selected_scores.append(score)
                    total_tokens += chunk_tokens
                break

            selected_chunks.append(chunk)
            selected_scores.append(score)
            total_tokens += chunk_tokens

        return selected_chunks, selected_scores, total_tokens

    async def _extract_sources(self, chunks: list[Chunk]) -> list[str]:
        """
        منابع منحصربه‌فرد را از chunk‌ها استخراج می‌کند.

        برای citation در پاسخ LLM استفاده می‌شود.
        document_id‌های unique را برمی‌گرداند (عنوان در صورت در دسترس بودن).

        Returns:
            لیست document_id‌های منحصربه‌فرد (یا عناوین اگر موجود باشند)
        """
        if not chunks:
            return []

        # document_id‌های unique را می‌گیریم (ترتیب حفظ می‌شود)
        seen_doc_ids: set[str] = set()
        unique_doc_ids: list[str] = []
        for chunk in chunks:
            if chunk.document_id not in seen_doc_ids:
                seen_doc_ids.add(chunk.document_id)
                unique_doc_ids.append(chunk.document_id)

        # سعی می‌کنیم عنوان سند را از DB بگیریم
        # اگر ناموفق بود، document_id را برمی‌گردانیم
        sources: list[str] = []
        for doc_id in unique_doc_ids:
            try:
                if chunks:
                    tenant_id = chunks[0].tenant_id
                    doc = await self._doc_repo.get_by_id(doc_id, tenant_id)
                    if doc:
                        sources.append(doc.title or doc_id)
                    else:
                        sources.append(doc_id)
                else:
                    sources.append(doc_id)
            except Exception:
                sources.append(doc_id)

        return sources

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """تخمین ساده توکن — ۱ توکن ≈ ۴ کاراکتر."""
        return max(1, len(text) // 4)
