"""
Hybrid Search Engine — ترکیب Semantic + BM25

این ماژول دو روش جستجو را ترکیب می‌کند:
  - Semantic Search (dense vectors): مفهوم و معنا
  - BM25 (keyword): اصطلاحات تخصصی، اسامی خاص، کدهای پزشکی

دو روش ترکیب score‌ها پیاده‌سازی شده:
  ۱. Linear Combination: score = α×semantic + (1-α)×bm25
     ساده، نیاز به normalization دارد
  ۲. Reciprocal Rank Fusion (RRF): score = Σ 1/(k + rank_i)
     robust، نیاز به normalization ندارد، توصیه‌شده برای MVP

پیش‌فرض: RRF — زیرا scale‌های score دو روش متفاوت است
         و RRF بدون نیاز به tuning خوب عمل می‌کند.

منبع: "Reciprocal Rank Fusion outperforms Condorcet and individual Rank
Learning Methods" — Cormack et al., SIGIR 2009
"""

from __future__ import annotations

import logging
import time
from enum import Enum

from sqlalchemy.ext.asyncio import AsyncSession

from core.interfaces.i_embedder import IEmbedder
from core.interfaces.i_retriever import IRetriever
from core.models.domain import RetrievalSession
from retrieval.search_engines.bm25_index import get_bm25_index_manager
from retrieval.search_engines.semantic_search import SemanticSearchEngine
from storage.repositories.chunk_repository import ChunkRepository
from storage.repositories.session_repository import RetrievalSessionRepository

logger = logging.getLogger(__name__)

# ثابت k در RRF — مقدار ۶۰ توصیه‌شده در paper اصلی
_RRF_K = 60


class FusionMethod(str, Enum):
    """روش ترکیب score‌های semantic و BM25."""
    RRF = "rrf"            # Reciprocal Rank Fusion (پیش‌فرض)
    LINEAR = "linear"      # ترکیب خطی: α×semantic + (1-α)×bm25


class HybridSearchEngine(IRetriever):
    """
    موتور جستجوی ترکیبی Semantic + BM25.

    پیاده‌سازی IRetriever است و جایگزین کامل SemanticSearchEngine می‌شود.
    retrieve() همان جستجوی semantic را اجرا می‌کند.
    retrieve_hybrid() ترکیب کامل را اجرا می‌کند.
    """

    def __init__(
        self,
        session: AsyncSession,
        embedder: IEmbedder,
        fusion_method: FusionMethod = FusionMethod.RRF,
        log_sessions: bool = True,
    ) -> None:
        """
        Args:
            session:        AsyncSession دیتابیس
            embedder:       IEmbedder برای semantic search
            fusion_method:  روش ترکیب score‌ها
            log_sessions:   ثبت RetrievalSession در DB
        """
        self._session = session
        self._embedder = embedder
        self._fusion_method = fusion_method
        self._log_sessions = log_sessions

        self._semantic_engine = SemanticSearchEngine(
            session=session,
            embedder=embedder,
            log_sessions=False,  # ما خودمان log می‌کنیم
        )
        self._chunk_repo = ChunkRepository(session)
        self._session_repo = RetrievalSessionRepository(session)
        self._bm25_manager = get_bm25_index_manager()

    # ------------------------------------------------------------------
    # IRetriever
    # ------------------------------------------------------------------

    async def retrieve(
        self,
        query: str,
        workspace_id: str,
        tenant_id: str,
        top_k: int = 10,
        filters: dict | None = None,
    ) -> RetrievalSession:
        """
        Semantic-only retrieval.

        برای استفاده در workspaceهایی که BM25 index هنوز warm نشده
        یا وقتی hybrid نیاز نیست.
        """
        return await self._semantic_engine.retrieve(
            query=query,
            workspace_id=workspace_id,
            tenant_id=tenant_id,
            top_k=top_k,
            filters=filters,
        )

    async def retrieve_hybrid(
        self,
        query: str,
        workspace_id: str,
        tenant_id: str,
        top_k: int = 10,
        alpha: float = 0.5,
        filters: dict | None = None,
    ) -> RetrievalSession:
        """
        Hybrid retrieval — Semantic + BM25 با score fusion.

        Args:
            query:        متن query کاربر
            workspace_id: محدوده جستجو
            tenant_id:    ایزولاسیون tenant
            top_k:        تعداد نتایج نهایی
            alpha:        وزن semantic (0.0=BM25 خالص، 1.0=Semantic خالص)
                          فقط در FusionMethod.LINEAR استفاده می‌شود
            filters:      فیلترهای متادیتا اضافی

        Returns:
            RetrievalSession با chunk_id‌های fused و score‌های ترکیبی
        """
        t0 = time.perf_counter()

        # ─── جستجوی موازی — هر دو روش روی یک query ───────────────────
        # برای MVP به‌صورت sequential (در production می‌توان asyncio.gather کرد)

        # ۱. Semantic search (top_k × 2 برای pool بزرگ‌تر برای fusion)
        pool_size = min(top_k * 2, 50)

        semantic_results = await self._semantic_engine.retrieve_with_vectors(
            query=query,
            workspace_id=workspace_id,
            tenant_id=tenant_id,
            top_k=pool_size,
            filters=filters,
        )

        # ۲. BM25 search
        bm25_results = await self._bm25_search(
            query=query,
            workspace_id=workspace_id,
            tenant_id=tenant_id,
            top_k=pool_size,
        )

        # ۳. Score fusion
        if self._fusion_method == FusionMethod.RRF:
            fused = _reciprocal_rank_fusion(semantic_results, bm25_results)
        else:
            fused = _linear_combination(semantic_results, bm25_results, alpha)

        # ۴. گرفتن top_k نتایج نهایی
        top_results = fused[:top_k]
        chunk_ids = [cid for cid, _ in top_results]
        scores = [score for _, score in top_results]

        latency_ms = (time.perf_counter() - t0) * 1000

        logger.info(
            "Hybrid retrieval کامل شد",
            extra={
                "fusion_method": self._fusion_method.value,
                "semantic_results": len(semantic_results),
                "bm25_results": len(bm25_results),
                "fused_results": len(top_results),
                "latency_ms": round(latency_ms, 2),
                "workspace_id": workspace_id,
            },
        )

        # ۵. ثبت session
        retrieval_session = RetrievalSession(
            query=query,
            retrieved_chunks=chunk_ids,
            scores=scores,
            workspace_id=workspace_id,
            tenant_id=tenant_id,
        )

        if self._log_sessions and chunk_ids:
            await self._session_repo.create(retrieval_session)

        return retrieval_session

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _bm25_search(
        self,
        query: str,
        workspace_id: str,
        tenant_id: str,
        top_k: int,
    ) -> list[tuple[str, float]]:
        """
        BM25 جستجو می‌کند.

        در صورت خطا (rank-bm25 نصب نیست یا index خالی است)
        لیست خالی برمی‌گرداند تا hybrid به pure semantic تنزل یابد.
        """
        try:
            index = await self._bm25_manager.get_index(
                workspace_id=workspace_id,
                tenant_id=tenant_id,
                chunk_repo=self._chunk_repo,
            )
            return index.search(query, top_k)
        except ImportError as e:
            logger.warning(
                "rank-bm25 نصب نیست — فقط semantic search",
                extra={"error": str(e)},
            )
            return []
        except Exception as e:
            logger.error(
                "خطا در BM25 search — fallback به semantic",
                extra={"error": str(e)},
                exc_info=True,
            )
            return []


# ---------------------------------------------------------------------------
# Score Fusion Algorithms
# ---------------------------------------------------------------------------


def _reciprocal_rank_fusion(
    semantic_results: list[tuple[str, float]],
    bm25_results: list[tuple[str, float]],
    k: int = _RRF_K,
) -> list[tuple[str, float]]:
    """
    Reciprocal Rank Fusion — ترکیب دو فهرست رتبه‌بندی‌شده.

    فرمول: RRF(d) = Σ 1/(k + rank(d, list_i))

    مزیت: مقیاس score‌ها مهم نیست — فقط رتبه اهمیت دارد.

    Args:
        semantic_results: لیست (chunk_id, score) از semantic
        bm25_results:     لیست (chunk_id, score) از BM25
        k:                ثابت smoothing (معمولاً 60)

    Returns:
        لیست fused (chunk_id, rrf_score) مرتب‌شده نزولی
    """
    rrf_scores: dict[str, float] = {}

    # افزودن score‌های semantic
    for rank, (chunk_id, _) in enumerate(semantic_results, start=1):
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (k + rank)

    # افزودن score‌های BM25
    for rank, (chunk_id, _) in enumerate(bm25_results, start=1):
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (k + rank)

    # مرتب‌سازی نزولی بر اساس RRF score
    fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return fused


def _linear_combination(
    semantic_results: list[tuple[str, float]],
    bm25_results: list[tuple[str, float]],
    alpha: float = 0.5,
) -> list[tuple[str, float]]:
    """
    Linear Combination — ترکیب خطی score‌های نرمال‌شده.

    فرمول: score = α × semantic_norm + (1-α) × bm25_norm

    نیاز به min-max normalization دارد چون scale‌ها متفاوت است.

    Args:
        semantic_results: لیست (chunk_id, score) از semantic [0, 1]
        bm25_results:     لیست (chunk_id, score) از BM25 [0, ∞)
        alpha:            وزن semantic (0.0=BM25 خالص، 1.0=Semantic خالص)

    Returns:
        لیست fused (chunk_id, combined_score) مرتب‌شده نزولی
    """
    # Normalization
    sem_norm = _min_max_normalize(dict(semantic_results))
    bm25_norm = _min_max_normalize(dict(bm25_results))

    # Union همه chunk_id‌ها
    all_ids = set(sem_norm.keys()) | set(bm25_norm.keys())

    combined: dict[str, float] = {
        cid: alpha * sem_norm.get(cid, 0.0) + (1 - alpha) * bm25_norm.get(cid, 0.0)
        for cid in all_ids
    }

    return sorted(combined.items(), key=lambda x: x[1], reverse=True)


def _min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    """
    Min-max normalization به بازه [0, 1].

    Args:
        scores: دیکشنری chunk_id → score

    Returns:
        همان دیکشنری با score‌های نرمال‌شده
    """
    if not scores:
        return {}

    min_val = min(scores.values())
    max_val = max(scores.values())

    if max_val == min_val:
        return {k: 1.0 for k in scores}

    return {
        k: (v - min_val) / (max_val - min_val)
        for k, v in scores.items()
    }
