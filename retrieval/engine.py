"""
Retrieval Engine — ارکستراسیون کامل pipeline بازیابی

این ماژول تمام اجزا را کنار هم می‌گذارد:

  Query
    │
    ▼
  QueryExpander.expand()           ← نرمال‌سازی (+ HyDE اختیاری)
    │
    ▼
  HybridSearchEngine.retrieve_hybrid()  ← Semantic + BM25 + RRF fusion
    │  RetrievalSession (chunk_ids)
    ▼
  ChunkRepository.get_many_by_ids()     ← بارگذاری محتوای chunks
    │
    ▼
  IReranker.rerank()               ← CrossEncoder یا Passthrough
    │  (Chunk, score)[]
    ▼
  ContextAssembler.assemble()      ← Dedup + TokenBudget + Citations
    │
    ▼
  RetrievedContext                 ← آماده برای LLM

این کلاس تنها نقطه‌ای است که API و Generation Layer با آن صحبت می‌کنند.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from core.interfaces.i_embedder import IEmbedder
from core.interfaces.i_reranker import IReranker
from core.models.domain import RetrievedContext, RetrievalSession
from retrieval.context_assembler import ContextAssembler
from retrieval.rerankers.cross_encoder_reranker import PassthroughReranker
from retrieval.search_engines.hybrid_search import FusionMethod, HybridSearchEngine
from retrieval.search_engines.query_expander import QueryExpander
from retrieval.search_engines.semantic_search import SemanticSearchEngine
from storage.repositories.chunk_repository import ChunkRepository
from storage.repositories.session_repository import RetrievalSessionRepository

logger = logging.getLogger(__name__)


@dataclass
class RetrievalConfig:
    """
    تنظیمات Retrieval Engine.

    از Settings.retrieval خوانده می‌شود اما می‌توان به‌صورت
    per-request override کرد.
    """

    top_k: int = 10
    use_hybrid: bool = True
    alpha: float = 0.5                        # وزن semantic در hybrid
    fusion_method: FusionMethod = FusionMethod.RRF
    reranker_top_k: int | None = None         # None = همه نتایج
    token_budget: int = 3000
    log_sessions: bool = True
    metadata_filters: dict | None = None      # فیلترهای اضافی


class RetrievalEngine:
    """
    موتور بازیابی اصلی — single entry point برای تمام query‌ها.

    Dependency Injection:
      - session:  AsyncSession از FastAPI Depends(get_db)
      - embedder: IEmbedder از indexing pipeline
      - reranker: IReranker (CrossEncoder یا Passthrough)
    """

    def __init__(
        self,
        session: AsyncSession,
        embedder: IEmbedder,
        reranker: IReranker | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:
        """
        Args:
            session:  AsyncSession دیتابیس
            embedder: IEmbedder — همان embedder که در indexing استفاده شد
            reranker: IReranker — None = PassthroughReranker
            config:   RetrievalConfig — None = defaults
        """
        self._session = session
        self._embedder = embedder
        self._reranker = reranker or PassthroughReranker()
        self._config = config or RetrievalConfig()

        # اجزای داخلی
        self._query_expander = QueryExpander()
        self._hybrid_engine = HybridSearchEngine(
            session=session,
            embedder=embedder,
            fusion_method=self._config.fusion_method,
            log_sessions=False,  # ما خودمان log می‌کنیم
        )
        self._semantic_engine = SemanticSearchEngine(
            session=session,
            embedder=embedder,
            log_sessions=False,
        )
        self._chunk_repo = ChunkRepository(session)
        self._session_repo = RetrievalSessionRepository(session)
        self._assembler = ContextAssembler(
            session=session,
            token_budget=self._config.token_budget,
        )

    # ------------------------------------------------------------------
    # Public API — تنها متد مورد نیاز API Layer
    # ------------------------------------------------------------------

    async def retrieve(
        self,
        query: str,
        workspace_id: str,
        tenant_id: str,
        config_override: RetrievalConfig | None = None,
    ) -> RetrievedContext:
        """
        Pipeline کامل بازیابی را اجرا می‌کند.

        Args:
            query:           متن query کاربر (raw)
            workspace_id:    محدوده جستجو
            tenant_id:       ایزولاسیون tenant
            config_override: تنظیمات per-request (اختیاری)

        Returns:
            RetrievedContext آماده برای ارسال به LLM
        """
        cfg = config_override or self._config
        t0 = time.perf_counter()

        # ─── Step 1: Query Expansion ────────────────────────────────────
        expanded_query = await self._query_expander.expand(query)

        # ─── Step 2: Search ─────────────────────────────────────────────
        retrieval_session = await self._run_search(
            expanded_query, workspace_id, tenant_id, cfg
        )

        if not retrieval_session.retrieved_chunks:
            logger.info(
                "هیچ نتیجه‌ای یافت نشد",
                extra={"query": query[:100], "workspace_id": workspace_id},
            )
            return RetrievedContext(
                chunks=[], scores=[], sources=[], token_budget_used=0
            )

        # ─── Step 3: بارگذاری محتوای chunks ────────────────────────────
        chunks = await self._chunk_repo.get_many_by_ids(
            chunk_ids=retrieval_session.retrieved_chunks,
            tenant_id=tenant_id,
        )
        score_map = dict(
            zip(retrieval_session.retrieved_chunks, retrieval_session.scores)
        )
        chunks_with_scores = [
            (chunk, score_map.get(chunk.chunk_id, 0.0))
            for chunk in chunks
        ]

        # ─── Step 4: Reranking ──────────────────────────────────────────
        reranked = await self._reranker.rerank(
            query=expanded_query,
            chunks=[c for c, _ in chunks_with_scores],
            top_k=cfg.reranker_top_k or cfg.top_k,
        )

        # ─── Step 5: Context Assembly ───────────────────────────────────
        context = await self._assembler.assemble(
            retrieval_session=retrieval_session,
            reranked_chunks=reranked,
        )

        # ─── Step 6: Logging ────────────────────────────────────────────
        latency_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "Retrieval pipeline کامل شد",
            extra={
                "query_len": len(query),
                "results_count": len(context.chunks),
                "tokens_used": context.token_budget_used,
                "latency_ms": round(latency_ms, 2),
                "workspace_id": workspace_id,
                "use_hybrid": cfg.use_hybrid,
            },
        )

        # ─── Step 7: Log session ────────────────────────────────────────
        if cfg.log_sessions:
            final_session = RetrievalSession(
                query=query,
                retrieved_chunks=[c.chunk_id for c in context.chunks],
                scores=context.scores,
                workspace_id=workspace_id,
                tenant_id=tenant_id,
            )
            await self._session_repo.create(final_session)

        return context

    async def retrieve_raw(
        self,
        query: str,
        workspace_id: str,
        tenant_id: str,
        top_k: int = 10,
        use_hybrid: bool = True,
    ) -> RetrievalSession:
        """
        فقط RetrievalSession را برمی‌گرداند (بدون context assembly).

        برای evaluation و logging مستقیم مفید است.

        Returns:
            RetrievalSession با chunk_ids و scores
        """
        expanded = await self._query_expander.expand(query)
        cfg = RetrievalConfig(top_k=top_k, use_hybrid=use_hybrid)
        return await self._run_search(expanded, workspace_id, tenant_id, cfg)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _run_search(
        self,
        query: str,
        workspace_id: str,
        tenant_id: str,
        cfg: RetrievalConfig,
    ) -> RetrievalSession:
        """
        Search مناسب را بر اساس config اجرا می‌کند.
        """
        filters = cfg.metadata_filters

        if cfg.use_hybrid:
            return await self._hybrid_engine.retrieve_hybrid(
                query=query,
                workspace_id=workspace_id,
                tenant_id=tenant_id,
                top_k=cfg.top_k,
                alpha=cfg.alpha,
                filters=filters,
            )
        else:
            return await self._semantic_engine.retrieve(
                query=query,
                workspace_id=workspace_id,
                tenant_id=tenant_id,
                top_k=cfg.top_k,
                filters=filters,
            )


def create_retrieval_engine(
    session: AsyncSession,
    embedder: IEmbedder,
    reranker_enabled: bool = False,
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    top_k: int = 10,
    use_hybrid: bool = True,
    alpha: float = 0.5,
    token_budget: int = 3000,
) -> RetrievalEngine:
    """
    Factory function برای ساخت RetrievalEngine از settings.

    Args:
        session:          AsyncSession
        embedder:         IEmbedder
        reranker_enabled: فعال‌سازی CrossEncoder reranker
        reranker_model:   نام مدل cross-encoder
        top_k:            تعداد نتایج
        use_hybrid:       استفاده از hybrid search
        alpha:            وزن semantic در hybrid
        token_budget:     حداکثر توکن context

    Returns:
        RetrievalEngine آماده استفاده
    """
    if reranker_enabled:
        from retrieval.rerankers.cross_encoder_reranker import CrossEncoderReranker
        reranker = CrossEncoderReranker(model_name=reranker_model)
    else:
        reranker = PassthroughReranker()

    config = RetrievalConfig(
        top_k=top_k,
        use_hybrid=use_hybrid,
        alpha=alpha,
        token_budget=token_budget,
    )

    return RetrievalEngine(
        session=session,
        embedder=embedder,
        reranker=reranker,
        config=config,
    )
