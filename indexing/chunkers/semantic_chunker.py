"""
Semantic Chunker — تقطیع بر اساس شباهت معنایی

الگوریتم:
  ۱. متن را به جملات تقسیم می‌کند
  ۲. هر جمله را embed می‌کند (با local model سبک)
  ۳. شباهت cosine بین جملات مجاور را محاسبه می‌کند
  ۴. جایی که شباهت به‌طور چشمگیری کاهش می‌یابد → مرز chunk
  ۵. chunk‌ها را تا رسیدن به اندازه مناسب ترکیب می‌کند

مزیت نسبت به RecursiveChunker:
  - مرزهای chunk با مرزهای معنایی منطبق‌اند (نه فقط ساختار)
  - برای متون فاقد ساختار واضح (مثلاً transcript) بهتر عمل می‌کند

هزینه:
  - نیاز به model embedding (حتی اگر سبک) → کندتر از recursive
  - برای متون کوتاه مزیتی ندارد

Fallback:
  اگر sentence-transformers موجود نباشد به RecursiveChunker fallback می‌کند.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from core.interfaces.i_chunker import IChunker
from core.models.domain import Chunk
from indexing.chunkers.recursive_chunker import RecursiveChunker

logger = logging.getLogger(__name__)

# آستانه کاهش شباهت برای تشخیص مرز chunk
_DEFAULT_BREAKPOINT_THRESHOLD = 0.3

# حداقل و حداکثر تعداد جمله در هر chunk
_MIN_SENTENCES = 2
_MAX_SENTENCES = 20


def _split_sentences(text: str) -> list[str]:
    """
    متن را به جملات تقسیم می‌کند.

    از الگوی regex برای پشتیبانی از فارسی و انگلیسی استفاده می‌کند.
    """
    # الگو: نقطه/سؤال/تعجب + فاصله یا newline (انگلیسی و فارسی)
    pattern = re.compile(r"(?<=[.!?؟۔])\s+|(?<=\n)")
    sentences = pattern.split(text)
    # فیلتر جملات خیلی کوتاه (احتمالاً artifacts)
    return [s.strip() for s in sentences if len(s.strip()) > 10]


def _cosine_similarity(v1: list[float], v2: list[float]) -> float:
    """cosine similarity دو بردار."""
    import math
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


class SemanticChunker(IChunker):
    """
    پیاده‌سازی تقطیع معنایی.

    برای فعال‌سازی نیاز به sentence-transformers دارد.
    در صورت عدم وجود به RecursiveChunker fallback می‌کند.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        breakpoint_threshold: float = _DEFAULT_BREAKPOINT_THRESHOLD,
        embedding_model: str = "all-MiniLM-L6-v2",
    ) -> None:
        """
        Args:
            chunk_size:            حداکثر تعداد کاراکتر هر chunk
            chunk_overlap:         هم‌پوشانی متنی
            breakpoint_threshold:  آستانه کاهش شباهت برای تشخیص مرز
            embedding_model:       نام مدل sentence-transformers (سبک)
        """
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._breakpoint_threshold = breakpoint_threshold
        self._embedding_model_name = embedding_model
        self._model = None  # lazy load
        self._fallback = RecursiveChunker(chunk_size, chunk_overlap)

    @property
    def strategy_name(self) -> str:
        return "semantic"

    def chunk(
        self,
        text: str,
        document_id: str,
        workspace_id: str,
        tenant_id: str,
    ) -> list[Chunk]:
        """
        متن را بر اساس شباهت معنایی تقطیع می‌کند.

        اگر sentence-transformers موجود نباشد یا جملات کمتر از حد لازم باشند،
        به RecursiveChunker fallback می‌کند.
        """
        sentences = _split_sentences(text)

        if len(sentences) < _MIN_SENTENCES * 2:
            logger.debug(
                "جملات کم — fallback به recursive chunker",
                extra={"sentence_count": len(sentences), "document_id": document_id},
            )
            return self._fallback.chunk(text, document_id, workspace_id, tenant_id)

        try:
            model = self._get_model()
        except ImportError:
            logger.warning(
                "sentence-transformers موجود نیست — fallback به recursive",
                extra={"document_id": document_id},
            )
            return self._fallback.chunk(text, document_id, workspace_id, tenant_id)

        # محاسبه embedding هر جمله
        embeddings = model.encode(sentences, show_progress_bar=False)

        # محاسبه شباهت بین جملات مجاور
        similarities = [
            _cosine_similarity(embeddings[i].tolist(), embeddings[i + 1].tolist())
            for i in range(len(embeddings) - 1)
        ]

        # تشخیص مرزهای chunk
        breakpoints = self._find_breakpoints(similarities)

        # گروه‌بندی جملات بر اساس مرزها
        sentence_groups = self._group_sentences(sentences, breakpoints)

        # ادغام گروه‌های کوچک و تقسیم گروه‌های بزرگ
        final_texts = self._normalize_groups(sentence_groups)

        # ساخت Chunk objects
        chunks: list[Chunk] = []
        for idx, content in enumerate(final_texts):
            content = content.strip()
            if not content:
                continue
            chunks.append(
                Chunk(
                    document_id=document_id,
                    workspace_id=workspace_id,
                    tenant_id=tenant_id,
                    content=content,
                    chunk_index=idx,
                    token_count=max(1, len(content) // 4),
                )
            )

        logger.debug(
            "Semantic chunking کامل شد",
            extra={
                "document_id": document_id,
                "chunk_count": len(chunks),
                "sentence_count": len(sentences),
            },
        )
        return chunks

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_model(self):
        """Lazy load برای sentence-transformers."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self._embedding_model_name)
            except ImportError:
                raise ImportError(
                    "sentence-transformers نصب نیست:\n"
                    "pip install sentence-transformers"
                )
        return self._model

    def _find_breakpoints(self, similarities: list[float]) -> list[int]:
        """
        ایندکس‌هایی که شباهت به‌طور چشمگیری کاهش یافته را برمی‌گرداند.

        از میانگین متحرک استفاده می‌کند تا نویز کاهش یابد.
        """
        if not similarities:
            return []

        avg = sum(similarities) / len(similarities)
        threshold = max(0.0, avg - self._breakpoint_threshold)

        breakpoints = [
            i for i, sim in enumerate(similarities)
            if sim < threshold
        ]
        return breakpoints

    def _group_sentences(
        self, sentences: list[str], breakpoints: list[int]
    ) -> list[list[str]]:
        """جملات را بر اساس مرزها گروه‌بندی می‌کند."""
        breakpoint_set = set(breakpoints)
        groups: list[list[str]] = []
        current_group: list[str] = []

        for i, sentence in enumerate(sentences):
            current_group.append(sentence)
            if i in breakpoint_set:
                groups.append(current_group)
                current_group = []

        if current_group:
            groups.append(current_group)

        return groups

    def _normalize_groups(self, groups: list[list[str]]) -> list[str]:
        """
        گروه‌های خیلی بزرگ را تقسیم و خیلی کوچک را ادغام می‌کند.
        """
        texts: list[str] = []
        for group in groups:
            group_text = " ".join(group)
            if len(group_text) > self._chunk_size:
                # گروه بزرگ را با recursive تقسیم می‌کنیم
                sub_chunks = self._fallback.chunk(
                    group_text, "__temp__", "__temp__", "__temp__"
                )
                texts.extend([c.content for c in sub_chunks])
            else:
                texts.append(group_text)

        # ادغام گروه‌های خیلی کوچک با گروه بعدی
        merged: list[str] = []
        buffer = ""
        for text in texts:
            if len(buffer) + len(text) <= self._chunk_size:
                buffer = (buffer + " " + text).strip()
            else:
                if buffer:
                    merged.append(buffer)
                buffer = text
        if buffer:
            merged.append(buffer)

        return merged
