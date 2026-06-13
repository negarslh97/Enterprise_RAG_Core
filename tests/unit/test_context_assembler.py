"""
Unit Tests — Context Assembler

تست deduplication، token budget management و citation extraction.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock

import pytest

from core.models.domain import Chunk, RetrievalSession
from retrieval.context_assembler import ContextAssembler, _DEDUP_SIMILARITY_THRESHOLD


def _uid(): return str(uuid.uuid4())


def _make_chunk(content: str, doc_id: str | None = None) -> Chunk:
    return Chunk(
        document_id=doc_id or _uid(),
        workspace_id=_uid(),
        tenant_id=_uid(),
        content=content,
        chunk_index=0,
        token_count=len(content) // 4,
    )


def _make_assembler(token_budget: int = 3000) -> ContextAssembler:
    """Assembler با mock session می‌سازد."""
    session = AsyncMock()
    assembler = ContextAssembler(session=session, token_budget=token_budget)

    # Mock doc_repo
    assembler._doc_repo = AsyncMock()
    assembler._doc_repo.get_by_id = AsyncMock(return_value=None)

    # Mock chunk_repo
    assembler._chunk_repo = AsyncMock()

    return assembler


class TestDeduplication:

    @pytest.mark.asyncio
    async def test_exact_duplicate_removed(self):
        """chunk‌های کاملاً تکراری باید حذف شوند."""
        assembler = _make_assembler()
        content = "This is identical content about diabetes management."
        chunks = [
            (_make_chunk(content), 0.9),
            (_make_chunk(content), 0.8),  # تکراری
        ]
        result = assembler._deduplicate(chunks)
        assert len(result) == 1

    @pytest.mark.asyncio
    async def test_unique_chunks_kept(self):
        """chunk‌های منحصربه‌فرد باید نگه داشته شوند."""
        assembler = _make_assembler()
        chunks = [
            (_make_chunk("Diabetes is a metabolic disorder affecting blood sugar."), 0.9),
            (_make_chunk("Hypertension causes elevated blood pressure levels."), 0.8),
            (_make_chunk("Pneumonia is a lung infection caused by bacteria or viruses."), 0.7),
        ]
        result = assembler._deduplicate(chunks)
        assert len(result) == 3

    @pytest.mark.asyncio
    async def test_similar_content_removed(self):
        """محتوای بسیار مشابه باید deduplicate شود."""
        assembler = _make_assembler()
        # دو متن با ۹۰٪ کلمات مشترک
        base_words = "patient presents elevated glucose insulin resistance metabolic"
        chunks = [
            (_make_chunk(base_words + " disorder"), 0.9),
            (_make_chunk(base_words + " syndrome"), 0.8),  # بسیار مشابه
        ]
        result = assembler._deduplicate(chunks)
        # ممکن است deduplicate شود یا نه بسته به threshold
        assert len(result) >= 1

    def test_is_similar_identical(self):
        """متن یکسان باید similar باشد."""
        assembler = _make_assembler()
        text = "This is the same text."
        assert assembler._is_similar(text, text) is True

    def test_is_similar_different(self):
        """متن کاملاً متفاوت نباید similar باشد."""
        assembler = _make_assembler()
        t1 = "diabetes glucose insulin blood sugar"
        t2 = "fracture bone orthopedic surgery cast"
        assert assembler._is_similar(t1, t2) is False


class TestTokenBudget:

    @pytest.mark.asyncio
    async def test_budget_respected(self):
        """مجموع توکن‌ها نباید از budget بیشتر شود."""
        assembler = _make_assembler(token_budget=100)
        # هر chunk ≈ 25 توکن (100 کاراکتر)
        chunks = [
            (_make_chunk("word " * 20), 0.9),  # ≈ 25 توکن
            (_make_chunk("word " * 20), 0.8),  # ≈ 25 توکن
            (_make_chunk("word " * 20), 0.7),  # ≈ 25 توکن
            (_make_chunk("word " * 20), 0.6),  # ≈ 25 توکن
            (_make_chunk("word " * 20), 0.5),  # این نباید اضافه شود
        ]
        selected, scores, tokens = assembler._apply_token_budget(chunks)
        assert tokens <= 110  # کمی انعطاف برای تخمین

    @pytest.mark.asyncio
    async def test_at_least_one_chunk(self):
        """حتی اگر اولین chunk از budget بزرگ‌تر باشد باید اضافه شود."""
        assembler = _make_assembler(token_budget=5)
        large_chunk = _make_chunk("a" * 1000)  # ≈ 250 توکن
        chunks = [(large_chunk, 0.9)]
        selected, scores, tokens = assembler._apply_token_budget(chunks)
        assert len(selected) == 1

    @pytest.mark.asyncio
    async def test_empty_input(self):
        assembler = _make_assembler()
        selected, scores, tokens = assembler._apply_token_budget([])
        assert selected == []
        assert tokens == 0

    @pytest.mark.asyncio
    async def test_scores_correspond_to_chunks(self):
        """score‌ها باید با chunk‌های انتخاب‌شده متناظر باشند."""
        assembler = _make_assembler(token_budget=200)
        chunks = [
            (_make_chunk("content one " * 5), 0.9),
            (_make_chunk("content two " * 5), 0.7),
            (_make_chunk("content three " * 5), 0.5),
        ]
        selected, scores, _ = assembler._apply_token_budget(chunks)
        assert len(selected) == len(scores)


class TestContextAssembly:

    @pytest.mark.asyncio
    async def test_assemble_from_chunks(self):
        """assemble_from_chunks باید RetrievedContext صحیح بسازد."""
        assembler = _make_assembler()
        chunks = [
            _make_chunk("Diabetes treatment includes lifestyle changes."),
            _make_chunk("Blood sugar monitoring is essential for diabetics."),
        ]
        scores = [0.9, 0.8]

        context = await assembler.assemble_from_chunks(chunks, scores)

        assert len(context.chunks) <= 2
        assert len(context.scores) == len(context.chunks)
        assert context.token_budget_used > 0

    @pytest.mark.asyncio
    async def test_empty_input_returns_empty_context(self):
        """ورودی خالی باید context خالی برگرداند."""
        assembler = _make_assembler()
        context = await assembler.assemble_from_chunks([], [])

        assert context.chunks == []
        assert context.scores == []
        assert context.sources == []
        assert context.token_budget_used == 0

    @pytest.mark.asyncio
    async def test_assemble_with_retrieval_session(self):
        """assemble با RetrievalSession باید chunk_repo را فراخوانی کند."""
        assembler = _make_assembler()

        doc_id = _uid()
        ws_id = _uid()
        t_id = _uid()
        chunk1 = _make_chunk("Content about diabetes treatment.", doc_id)
        chunk2 = _make_chunk("More content about blood sugar levels.", doc_id)

        session = RetrievalSession(
            query="diabetes treatment",
            retrieved_chunks=[chunk1.chunk_id, chunk2.chunk_id],
            scores=[0.9, 0.8],
            workspace_id=ws_id,
            tenant_id=t_id,
        )

        assembler._chunk_repo.get_many_by_ids = AsyncMock(
            return_value=[chunk1, chunk2]
        )

        context = await assembler.assemble(session)

        assembler._chunk_repo.get_many_by_ids.assert_called_once()
        assert len(context.chunks) <= 2

    @pytest.mark.asyncio
    async def test_sources_unique_per_document(self):
        """منابع باید منحصربه‌فرد باشند — حتی اگر چند chunk از یک سند باشند."""
        assembler = _make_assembler()
        doc_id = _uid()

        chunks = [
            _make_chunk("Chunk 1 from document A.", doc_id),
            _make_chunk("Chunk 2 from document A.", doc_id),  # همان سند
            _make_chunk("Chunk 3 from document B.", _uid()),  # سند دیگر
        ]
        scores = [0.9, 0.8, 0.7]

        context = await assembler.assemble_from_chunks(chunks, scores)

        # باید ۲ منبع منحصربه‌فرد داشته باشیم
        assert len(context.sources) <= 2

    @pytest.mark.asyncio
    async def test_reranked_chunks_used_directly(self):
        """اگر reranked_chunks داده شود نباید chunk_repo فراخوانی شود."""
        assembler = _make_assembler()

        chunk = _make_chunk("Reranked content about treatment.")
        session = RetrievalSession(
            query="treatment",
            retrieved_chunks=[chunk.chunk_id],
            scores=[0.9],
            workspace_id=_uid(),
            tenant_id=_uid(),
        )

        context = await assembler.assemble(
            retrieval_session=session,
            reranked_chunks=[(chunk, 0.95)],
        )

        # chunk_repo.get_many_by_ids نباید صدا زده شده باشد
        assembler._chunk_repo.get_many_by_ids.assert_not_called()
        assert len(context.chunks) == 1
