"""
Unit Tests — BM25 Index

تست tokenizer، index building و search با mock repository.
"""

from __future__ import annotations

import time
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from retrieval.search_engines.bm25_index import (
    BM25Index,
    BM25IndexManager,
    _tokenize,
    get_bm25_index_manager,
)


def _uid(): return str(uuid.uuid4())


class TestTokenizer:

    def test_english_lowercase(self):
        tokens = _tokenize("Hello World TEST")
        assert "hello" in tokens
        assert "world" in tokens
        assert "test" in tokens

    def test_removes_punctuation(self):
        tokens = _tokenize("pain, fever. cough!")
        assert "pain" in tokens
        assert "fever" in tokens
        assert "," not in tokens

    def test_persian_text(self):
        """متن فارسی باید بدون مشکل tokenize شود."""
        tokens = _tokenize("بیمار دچار درد قفسه سینه است")
        assert "بیمار" in tokens
        assert "درد" in tokens

    def test_single_char_filtered(self):
        """توکن‌های تک‌کاراکتری حذف می‌شوند."""
        tokens = _tokenize("a b c hello")
        assert "a" not in tokens
        assert "hello" in tokens

    def test_empty_text(self):
        assert _tokenize("") == []

    def test_whitespace_only(self):
        assert _tokenize("   \n\t  ") == []

    def test_mixed_language(self):
        """متن ترکیبی فارسی-انگلیسی باید tokenize شود."""
        tokens = _tokenize("glucose سطح 120 mg/dL است")
        assert "glucose" in tokens
        assert "است" in tokens


class TestBM25IndexSearch:

    @pytest.fixture
    def index(self):
        """یک BM25Index با ۵ chunk می‌سازد."""
        pytest.importorskip("rank_bm25", reason="rank-bm25 نصب نیست")
        from rank_bm25 import BM25Okapi

        chunk_ids = [_uid() for _ in range(5)]
        corpus = [
            ["diabetes", "glucose", "insulin", "blood", "sugar"],
            ["hypertension", "blood", "pressure", "heart", "rate"],
            ["pneumonia", "lung", "infection", "respiratory", "fever"],
            ["fracture", "bone", "orthopedic", "surgery", "cast"],
            ["depression", "mental", "health", "anxiety", "medication"],
        ]
        bm25 = BM25Okapi(corpus)
        return BM25Index(
            chunk_ids=chunk_ids,
            corpus=corpus,
            bm25=bm25,
        )

    def test_search_relevant_query(self, index):
        """جستجوی مرتبط باید نتایج مرتبط برگرداند."""
        results = index.search("glucose diabetes", top_k=3)
        assert len(results) > 0
        # اولین نتیجه باید chunk اول باشد (diabetes/glucose)
        assert results[0][0] == index.chunk_ids[0]

    def test_search_top_k_limit(self, index):
        """نتایج نباید از top_k بیشتر باشد."""
        results = index.search("blood", top_k=2)
        assert len(results) <= 2

    def test_search_irrelevant_query(self, index):
        """query بی‌ربط باید نتایج کمتری داشته باشد."""
        results = index.search("xyzabc123notaword", top_k=5)
        assert len(results) == 0

    def test_search_scores_positive(self, index):
        """score‌ها باید مثبت باشند."""
        results = index.search("diabetes insulin", top_k=5)
        for _, score in results:
            assert score > 0

    def test_search_sorted_descending(self, index):
        """نتایج باید نزولی مرتب باشند."""
        results = index.search("blood pressure heart", top_k=5)
        if len(results) >= 2:
            for i in range(len(results) - 1):
                assert results[i][1] >= results[i + 1][1]

    def test_is_expired(self, index):
        """TTL باید درست کار کند."""
        assert not index.is_expired(ttl=300)
        # زمان ساخت را به گذشته می‌بریم
        index.built_at = time.time() - 400
        assert index.is_expired(ttl=300)


class TestBM25IndexManager:

    @pytest.mark.asyncio
    async def test_build_and_cache(self):
        """Index باید ساخته و cache شود."""
        pytest.importorskip("rank_bm25", reason="rank-bm25 نصب نیست")

        # Mock chunk repository
        mock_chunk = MagicMock()
        mock_chunk.id = _uid()
        mock_chunk.content = "diabetes glucose insulin blood sugar treatment"

        mock_repo = AsyncMock()
        mock_repo.get_all = AsyncMock(return_value=[mock_chunk] * 3)

        manager = BM25IndexManager()
        ws_id = _uid()
        t_id = _uid()

        index1 = await manager.get_index(ws_id, t_id, mock_repo)
        index2 = await manager.get_index(ws_id, t_id, mock_repo)

        assert index1 is index2  # باید از cache برگردد
        assert mock_repo.get_all.call_count == 1  # فقط یک بار DB خوانده شود

    @pytest.mark.asyncio
    async def test_invalidate_clears_cache(self):
        """invalidate باید cache را پاک کند."""
        pytest.importorskip("rank_bm25", reason="rank-bm25 نصب نیست")

        mock_chunk = MagicMock()
        mock_chunk.id = _uid()
        mock_chunk.content = "test content for bm25 index building"

        mock_repo = AsyncMock()
        mock_repo.get_all = AsyncMock(return_value=[mock_chunk])

        manager = BM25IndexManager()
        ws_id, t_id = _uid(), _uid()

        await manager.get_index(ws_id, t_id, mock_repo)
        manager.invalidate(ws_id, t_id)
        await manager.get_index(ws_id, t_id, mock_repo)

        # باید دو بار DB خوانده شود (بعد از invalidate)
        assert mock_repo.get_all.call_count == 2

    @pytest.mark.asyncio
    async def test_empty_workspace(self):
        """workspace خالی باید index خالی بسازد (نه crash)."""
        pytest.importorskip("rank_bm25", reason="rank-bm25 نصب نیست")

        mock_repo = AsyncMock()
        mock_repo.get_all = AsyncMock(return_value=[])

        manager = BM25IndexManager()
        index = await manager.get_index(_uid(), _uid(), mock_repo)

        assert isinstance(index, BM25Index)
        results = index.search("any query", top_k=5)
        assert results == []

    def test_singleton(self):
        """get_bm25_index_manager باید singleton برگرداند."""
        m1 = get_bm25_index_manager()
        m2 = get_bm25_index_manager()
        assert m1 is m2
