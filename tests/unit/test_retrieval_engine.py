"""
Unit Tests — Retrieval Engine

تست ارکستراسیون کامل pipeline بازیابی با mock‌های ایزوله.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.models.domain import (
    Chunk, RetrievedContext, RetrievalSession, SourceType, DocumentStatus
)
from retrieval.engine import RetrievalConfig, RetrievalEngine, create_retrieval_engine
from retrieval.rerankers.cross_encoder_reranker import PassthroughReranker


def _uid(): return str(uuid.uuid4())


def _make_chunk(content: str) -> Chunk:
    return Chunk(
        document_id=_uid(), workspace_id=_uid(), tenant_id=_uid(),
        content=content, chunk_index=0, token_count=len(content) // 4,
    )


def _make_retrieval_session(ws_id: str, t_id: str, n: int = 3) -> RetrievalSession:
    chunk_ids = [_uid() for _ in range(n)]
    return RetrievalSession(
        query="test query",
        retrieved_chunks=chunk_ids,
        scores=[0.9 - i * 0.1 for i in range(n)],
        workspace_id=ws_id,
        tenant_id=t_id,
    )


def _make_fake_embedder():
    embedder = AsyncMock()
    embedder.model_name = "test-model"
    embedder.dimensions = 1536
    embedder.embed_query = AsyncMock(return_value=[0.1] * 1536)
    return embedder


class TestRetrievalEngine:

    def _make_engine(self, ws_id, t_id):
        session = AsyncMock()
        embedder = _make_fake_embedder()
        reranker = PassthroughReranker()
        config = RetrievalConfig(top_k=5, use_hybrid=False, log_sessions=False)

        engine = RetrievalEngine(
            session=session,
            embedder=embedder,
            reranker=reranker,
            config=config,
        )

        # Mock تمام اجزای داخلی
        retrieval_session = _make_retrieval_session(ws_id, t_id)
        engine._semantic_engine = AsyncMock()
        engine._semantic_engine.retrieve = AsyncMock(return_value=retrieval_session)

        engine._hybrid_engine = AsyncMock()
        engine._hybrid_engine.retrieve_hybrid = AsyncMock(return_value=retrieval_session)

        sample_chunks = [
            _make_chunk(f"content about topic {i}") for i in range(3)
        ]
        engine._chunk_repo = AsyncMock()
        engine._chunk_repo.get_many_by_ids = AsyncMock(return_value=sample_chunks)

        engine._session_repo = AsyncMock()
        engine._session_repo.create = AsyncMock()

        engine._assembler = AsyncMock()
        engine._assembler.assemble = AsyncMock(return_value=RetrievedContext(
            chunks=sample_chunks,
            scores=[0.9, 0.8, 0.7],
            sources=["doc1", "doc2"],
            token_budget_used=150,
        ))

        return engine

    @pytest.mark.asyncio
    async def test_retrieve_returns_context(self):
        """retrieve باید RetrievedContext برگرداند."""
        ws_id, t_id = _uid(), _uid()
        engine = self._make_engine(ws_id, t_id)

        context = await engine.retrieve(
            query="علائم دیابت چیست؟",
            workspace_id=ws_id,
            tenant_id=t_id,
        )

        assert isinstance(context, RetrievedContext)
        assert len(context.chunks) > 0
        assert context.token_budget_used > 0

    @pytest.mark.asyncio
    async def test_retrieve_uses_semantic_when_hybrid_off(self):
        """با use_hybrid=False باید semantic engine استفاده شود."""
        ws_id, t_id = _uid(), _uid()
        engine = self._make_engine(ws_id, t_id)
        engine._config.use_hybrid = False

        await engine.retrieve("query", ws_id, t_id)

        engine._semantic_engine.retrieve.assert_called_once()
        engine._hybrid_engine.retrieve_hybrid.assert_not_called()

    @pytest.mark.asyncio
    async def test_retrieve_uses_hybrid_when_on(self):
        """با use_hybrid=True باید hybrid engine استفاده شود."""
        ws_id, t_id = _uid(), _uid()
        engine = self._make_engine(ws_id, t_id)
        engine._config.use_hybrid = True

        await engine.retrieve("query", ws_id, t_id)

        engine._hybrid_engine.retrieve_hybrid.assert_called_once()
        engine._semantic_engine.retrieve.assert_not_called()

    @pytest.mark.asyncio
    async def test_retrieve_empty_results(self):
        """اگر هیچ نتیجه‌ای نباشد باید context خالی برگرداند."""
        ws_id, t_id = _uid(), _uid()
        engine = self._make_engine(ws_id, t_id)

        # session با لیست خالی
        engine._semantic_engine.retrieve = AsyncMock(return_value=RetrievalSession(
            query="unknown query",
            retrieved_chunks=[],
            scores=[],
            workspace_id=ws_id,
            tenant_id=t_id,
        ))

        context = await engine.retrieve("unknown query", ws_id, t_id)

        assert context.chunks == []
        assert context.scores == []

    @pytest.mark.asyncio
    async def test_retrieve_raw(self):
        """retrieve_raw باید RetrievalSession برگرداند."""
        ws_id, t_id = _uid(), _uid()
        engine = self._make_engine(ws_id, t_id)

        session = await engine.retrieve_raw("raw query", ws_id, t_id)

        assert isinstance(session, RetrievalSession)
        assert session.query == "raw query"

    @pytest.mark.asyncio
    async def test_query_expander_called(self):
        """QueryExpander باید query را قبل از search پردازش کند."""
        ws_id, t_id = _uid(), _uid()
        engine = self._make_engine(ws_id, t_id)

        with patch.object(
            engine._query_expander, "expand", wraps=engine._query_expander.expand
        ) as mock_expand:
            await engine.retrieve("my query", ws_id, t_id)
            mock_expand.assert_called_once_with("my query")

    @pytest.mark.asyncio
    async def test_config_override(self):
        """config_override باید جایگزین config پیش‌فرض شود."""
        ws_id, t_id = _uid(), _uid()
        engine = self._make_engine(ws_id, t_id)

        override = RetrievalConfig(top_k=20, use_hybrid=True)
        await engine.retrieve("query", ws_id, t_id, config_override=override)

        # با override.use_hybrid=True باید hybrid فراخوانی شود
        engine._hybrid_engine.retrieve_hybrid.assert_called_once()


class TestCreateRetrievalEngine:

    def test_creates_with_passthrough_reranker(self):
        """با reranker_enabled=False باید PassthroughReranker استفاده شود."""
        session = AsyncMock()
        embedder = _make_fake_embedder()

        engine = create_retrieval_engine(
            session=session,
            embedder=embedder,
            reranker_enabled=False,
        )

        assert isinstance(engine._reranker, PassthroughReranker)

    def test_config_applied(self):
        """تنظیمات باید درست اعمال شوند."""
        session = AsyncMock()
        embedder = _make_fake_embedder()

        engine = create_retrieval_engine(
            session=session,
            embedder=embedder,
            top_k=15,
            use_hybrid=True,
            alpha=0.7,
            token_budget=2000,
        )

        assert engine._config.top_k == 15
        assert engine._config.use_hybrid is True
        assert engine._config.alpha == pytest.approx(0.7)
        assert engine._config.token_budget == 2000


class TestPassthroughReranker:

    @pytest.mark.asyncio
    async def test_preserves_order(self):
        """PassthroughReranker باید ترتیب اصلی را حفظ کند."""
        reranker = PassthroughReranker()
        chunks = [_make_chunk(f"content {i}") for i in range(5)]
        result = await reranker.rerank("query", chunks)

        assert len(result) == 5
        for i, (chunk, score) in enumerate(result):
            assert chunk.chunk_id == chunks[i].chunk_id

    @pytest.mark.asyncio
    async def test_top_k_respected(self):
        """top_k باید تعداد نتایج را محدود کند."""
        reranker = PassthroughReranker()
        chunks = [_make_chunk(f"content {i}") for i in range(10)]
        result = await reranker.rerank("query", chunks, top_k=3)
        assert len(result) == 3

    @pytest.mark.asyncio
    async def test_empty_chunks(self):
        reranker = PassthroughReranker()
        result = await reranker.rerank("query", [])
        assert result == []


class TestQueryExpander:

    @pytest.mark.asyncio
    async def test_normalizes_whitespace(self):
        from retrieval.search_engines.query_expander import QueryExpander
        expander = QueryExpander()
        result = await expander.expand("  hello   world  ")
        assert result == "hello world"

    @pytest.mark.asyncio
    async def test_normalizes_crlf(self):
        from retrieval.search_engines.query_expander import QueryExpander
        expander = QueryExpander()
        result = await expander.expand("line1\r\nline2")
        assert "\r" not in result

    @pytest.mark.asyncio
    async def test_empty_query_raises(self):
        from retrieval.search_engines.query_expander import QueryExpander
        expander = QueryExpander()
        with pytest.raises(ValueError, match="خالی"):
            await expander.expand("")

    @pytest.mark.asyncio
    async def test_very_long_query_preserved(self):
        from retrieval.search_engines.query_expander import QueryExpander
        expander = QueryExpander()
        long_query = "word " * 100
        result = await expander.expand(long_query)
        assert len(result) > 0
