"""
Semantic Search Engine — جستجوی معنایی با بردار متراکم

این ماژول:
  ۱. query کاربر را با IEmbedder به بردار تبدیل می‌کند
  ۲. از VectorRepository برای جستجوی ANN با cosine similarity استفاده می‌کند
  ۳. chunk‌های کامل را بارگذاری می‌کند
  ۴. یک RetrievalSession لاگ می‌کند

اصل طراحی:
  این کلاس هیچ دانشی از BM25 یا hybrid ندارد.
  HybridSearchEngine آن را به‌عنوان یکی از دو بازو فراخوانی می‌کند.
"""

from __future__ import annotations

import logging
import time

from sqlalchemy.ext.asyncio import AsyncSession

from core.interfaces.i_embedder import IEmbedder
from core.interfaces.i_retriever import IRetriever
from core.models.domain import Chunk, RetrievalSession
from storage.repositories.chunk_repository import ChunkRepository
from storage.repositories.session_repository import RetrievalSessionRepository
from storage.repositories.vector_repository import VectorRepository

logger = logging.getLogger(__name__)


class SemanticSearchEngine(IRetriever):
    """
    پیاده‌سازی جستجوی معنایی خالص.

    از IEmbedder برای embed کردن query و از VectorRepository
    برای جستجوی ANN استفاده می‌کند.
    """

    def __init__(
        self,
        session: AsyncSession,
        embedder: IEmbedder,
        log_sessions: bool = True,
    ) -> None:
        """
        Args:
            session:      AsyncSession دیتابیس
            embedder:     IEmbedder برای تبدیل query به بردار
            log_sessions: آیا RetrievalSession در DB ثبت شود
        """
        self._session = session
        self._embedder = embedder
        self._log_sessions = log_sessions
        self._vector_repo = VectorRepository(session)
        self._chunk_repo = ChunkRepository(session)
        self._session_repo = RetrievalSessionRepository(session)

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
        جستجوی معنایی خالص.

        Args:
            query:        متن query کاربر
            workspace_id: محدوده جستجو
            tenant_id:    ایزولاسیون tenant
            top_k:        تعداد نتایج
            filters:      فیلترهای متادیتا اضافی (مثل tags)

        Returns:
            RetrievalSession با chunk_id‌ها و score‌های مرتب‌شده
        """
        t0 = time.perf_counter()

        self._validate_query(query)

        # ۱. embed کردن query
        query_vector = await self._embedder.embed_query(query)

        # ۲. ساخت فیلتر با tenant isolation اجباری
        search_filters = self._build_filters(
            tenant_id, workspace_id, filters
        )

        # ۳. جستجوی ANN در vector DB
        vector_results = await self._vector_repo.search(
            query_vector=query_vector,
            top_k=top_k,
            filters=search_filters,
        )

        chunk_ids = [r.chunk_id for r in vector_results]
        scores = [r.score for r in vector_results]

        latency_ms = (time.perf_counter() - t0) * 1000

        logger.info(
            "Semantic retrieval کامل شد",
            extra={
                "query_len": len(query),
                "results_count": len(chunk_ids),
                "latency_ms": round(latency_ms, 2),
                "workspace_id": workspace_id,
            },
        )

        # ۴. ثبت session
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
        SemanticSearchEngine از hybrid پشتیبانی نمی‌کند.

        برای hybrid از HybridSearchEngine استفاده کنید.
        این متد فقط برای سازگاری با IRetriever پیاده‌سازی شده
        و همان retrieve() را صدا می‌زند (alpha نادیده می‌گیرد).
        """
        logger.warning(
            "SemanticSearchEngine.retrieve_hybrid فراخوانی شد — "
            "alpha نادیده گرفته می‌شود. برای hybrid از HybridSearchEngine استفاده کنید."
        )
        return await self.retrieve(query, workspace_id, tenant_id, top_k, filters)

    # ------------------------------------------------------------------
    # Public helper — برای استفاده مستقیم از HybridSearchEngine
    # ------------------------------------------------------------------

    async def retrieve_with_vectors(
        self,
        query: str,
        workspace_id: str,
        tenant_id: str,
        top_k: int,
        filters: dict | None = None,
    ) -> list[tuple[str, float]]:
        """
        نتایج semantic را به‌صورت (chunk_id, score) برمی‌گرداند.

        برای استفاده در HybridSearchEngine در score fusion طراحی شده.

        Returns:
            لیست (chunk_id, score) مرتب‌شده بر اساس score نزولی
        """
        query_vector = await self._embedder.embed_query(query)
        search_filters = self._build_filters(tenant_id, workspace_id, filters)

        vector_results = await self._vector_repo.search(
            query_vector=query_vector,
            top_k=top_k,
            filters=search_filters,
        )
        return [(r.chunk_id, r.score) for r in vector_results]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_query(query: str) -> None:
        if not query or not query.strip():
            raise ValueError("query نمی‌تواند خالی باشد")
        if len(query) > 10000:
            raise ValueError(
                f"query خیلی طولانی است ({len(query)} کاراکتر). حداکثر: 10000"
            )

    @staticmethod
    def _build_filters(
        tenant_id: str,
        workspace_id: str,
        extra_filters: dict | None,
    ) -> dict:
        """
        فیلتر نهایی را می‌سازد.

        tenant_id و workspace_id همیشه اجباری هستند.
        extra_filters (مثل tags) اختیاری هستند.
        """
        filters = {
            "tenant_id": tenant_id,
            "workspace_id": workspace_id,
        }
        if extra_filters:
            filters.update(extra_filters)
        return filters
