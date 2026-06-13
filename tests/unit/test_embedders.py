"""
Unit Tests — Embedders

تست embedder‌ها با mock کامل API calls.
هیچ درخواست شبکه‌ای واقعی ارسال نمی‌شود.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.models.domain import Chunk, Embedding
from indexing.embedders.local_embedder import LocalEmbedder
from indexing.embedders.openai_embedder import OpenAIEmbedder


def _uid(): return str(uuid.uuid4())


def _make_chunk(idx: int = 0) -> Chunk:
    return Chunk(
        document_id=_uid(),
        workspace_id=_uid(),
        tenant_id=_uid(),
        content=f"This is chunk content number {idx} for testing embeddings.",
        chunk_index=idx,
        token_count=10,
    )


def _fake_vector(dims: int = 1536) -> list[float]:
    """بردار تصادفی برای mock."""
    import random
    return [random.uniform(-1, 1) for _ in range(dims)]


# ---------------------------------------------------------------------------
# OpenAIEmbedder
# ---------------------------------------------------------------------------


class TestOpenAIEmbedder:

    @pytest.fixture
    def embedder(self):
        return OpenAIEmbedder(
            api_key="sk-test-fake-key",
            model="text-embedding-3-small",
            dimensions=1536,
            batch_size=10,
        )

    def test_model_name(self, embedder):
        assert embedder.model_name == "text-embedding-3-small"

    def test_dimensions(self, embedder):
        assert embedder.dimensions == 1536

    def test_batch_size_capped(self):
        """batch_size نباید از MAX_BATCH_SIZE بزرگ‌تر شود."""
        embedder = OpenAIEmbedder(api_key="key", batch_size=9999)
        assert embedder._batch_size <= 2048

    @pytest.mark.asyncio
    async def test_embed_empty_returns_empty(self, embedder):
        result = await embedder.embed([])
        assert result == []

    @pytest.mark.asyncio
    async def test_embed_chunks_success(self, embedder):
        """embed باید برای هر chunk یک Embedding برگرداند."""
        chunks = [_make_chunk(i) for i in range(3)]
        fake_vectors = [_fake_vector() for _ in chunks]

        # Mock پاسخ OpenAI
        mock_response = MagicMock()
        mock_response.data = [
            MagicMock(embedding=v) for v in fake_vectors
        ]

        mock_client = AsyncMock()
        mock_client.embeddings.create = AsyncMock(return_value=mock_response)

        embedder._client = mock_client

        result = await embedder.embed(chunks)

        assert len(result) == 3
        for i, emb in enumerate(result):
            assert isinstance(emb, Embedding)
            assert emb.chunk_id == chunks[i].chunk_id
            assert emb.vector == fake_vectors[i]
            assert emb.model_name == "text-embedding-3-small"

    @pytest.mark.asyncio
    async def test_embed_preserves_order(self, embedder):
        """ترتیب Embedding‌ها باید با ترتیب Chunk‌ها یکسان باشد."""
        chunks = [_make_chunk(i) for i in range(5)]
        fake_vectors = [_fake_vector() for _ in chunks]

        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=v) for v in fake_vectors]

        mock_client = AsyncMock()
        mock_client.embeddings.create = AsyncMock(return_value=mock_response)
        embedder._client = mock_client

        result = await embedder.embed(chunks)

        for i, (chunk, emb) in enumerate(zip(chunks, result)):
            assert emb.chunk_id == chunk.chunk_id

    @pytest.mark.asyncio
    async def test_embed_batching(self, embedder):
        """chunk‌های بیشتر از batch_size باید در چند batch پردازش شوند."""
        embedder._batch_size = 3
        chunks = [_make_chunk(i) for i in range(7)]

        call_count = 0

        async def mock_create(**kwargs):
            nonlocal call_count
            call_count += 1
            batch_size = len(kwargs["input"])
            mock_resp = MagicMock()
            mock_resp.data = [MagicMock(embedding=_fake_vector()) for _ in range(batch_size)]
            return mock_resp

        mock_client = AsyncMock()
        mock_client.embeddings.create = mock_create
        embedder._client = mock_client

        result = await embedder.embed(chunks)

        assert len(result) == 7
        # ۷ chunk با batch_size=3 باید ۳ batch باشد (3+3+1)
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_embed_query_success(self, embedder):
        """embed_query باید یک بردار برگرداند."""
        fake_vec = _fake_vector()
        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=fake_vec)]

        mock_client = AsyncMock()
        mock_client.embeddings.create = AsyncMock(return_value=mock_response)
        embedder._client = mock_client

        result = await embedder.embed_query("What is diabetes?")

        assert result == fake_vec

    @pytest.mark.asyncio
    async def test_embed_query_empty_raises(self, embedder):
        """query خالی باید ValueError بدهد."""
        with pytest.raises(ValueError, match="خالی"):
            await embedder.embed_query("")

    @pytest.mark.asyncio
    async def test_rate_limit_retry(self, embedder):
        """Rate limit باید retry شود."""
        import asyncio

        fake_vec = _fake_vector()
        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=fake_vec)]

        call_count = 0

        async def flaky_create(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise Exception("Rate limit exceeded 429")
            return mock_response

        mock_client = AsyncMock()
        mock_client.embeddings.create = flaky_create
        embedder._client = mock_client

        # با patch کردن asyncio.sleep از انتظار واقعی جلوگیری می‌کنیم
        with patch("indexing.embedders.openai_embedder.asyncio.sleep", new_callable=AsyncMock):
            result = await embedder.embed_query("test query")

        assert result == fake_vec
        assert call_count == 2

    @staticmethod
    def test_is_rate_limit_error():
        assert OpenAIEmbedder._is_rate_limit_error(Exception("Rate limit exceeded"))
        assert OpenAIEmbedder._is_rate_limit_error(Exception("429 too many requests"))
        assert not OpenAIEmbedder._is_rate_limit_error(Exception("Network error"))


# ---------------------------------------------------------------------------
# LocalEmbedder
# ---------------------------------------------------------------------------


class TestLocalEmbedder:

    @pytest.fixture
    def embedder(self):
        return LocalEmbedder(
            model_name="all-MiniLM-L6-v2",
            batch_size=32,
        )

    def test_model_name(self, embedder):
        assert embedder.model_name == "all-MiniLM-L6-v2"

    @pytest.mark.asyncio
    async def test_embed_empty_returns_empty(self, embedder):
        result = await embedder.embed([])
        assert result == []

    @pytest.mark.asyncio
    async def test_embed_with_mock_model(self, embedder):
        """LocalEmbedder را با mock sentence_transformers تست می‌کنیم."""
        import numpy as np

        chunks = [_make_chunk(i) for i in range(3)]
        fake_vectors = np.array([_fake_vector(384) for _ in chunks])

        mock_model = MagicMock()
        mock_model.encode = MagicMock(return_value=fake_vectors)
        mock_model.get_sentence_embedding_dimension = MagicMock(return_value=384)
        embedder._model = mock_model
        embedder._dims = 384

        result = await embedder.embed(chunks)

        assert len(result) == 3
        for i, emb in enumerate(result):
            assert isinstance(emb, Embedding)
            assert emb.chunk_id == chunks[i].chunk_id
            assert len(emb.vector) == 384

    @pytest.mark.asyncio
    async def test_embed_query_with_mock_model(self, embedder):
        """embed_query با mock model."""
        import numpy as np

        fake_vec = np.array(_fake_vector(384))
        mock_model = MagicMock()
        mock_model.encode = MagicMock(return_value=fake_vec)
        embedder._model = mock_model
        embedder._dims = 384

        result = await embedder.embed_query("test query")
        assert len(result) == 384

    @pytest.mark.asyncio
    async def test_embed_query_empty_raises(self, embedder):
        with pytest.raises(ValueError, match="خالی"):
            await embedder.embed_query("")

    def test_load_model_raises_without_package(self, embedder):
        """بدون sentence-transformers باید ImportError بدهد."""
        with patch.dict("sys.modules", {"sentence_transformers": None}):
            embedder._model = None
            with pytest.raises((ImportError, Exception)):
                embedder._load_model()


# ---------------------------------------------------------------------------
# Embedder Factory
# ---------------------------------------------------------------------------


class TestEmbedderFactory:

    def test_create_openai_embedder(self):
        from core.config.settings import EmbeddingSettings, SecuritySettings
        from indexing.embedders.factory import create_embedder

        emb_settings = EmbeddingSettings()
        emb_settings.__dict__["provider"] = "openai"
        emb_settings.__dict__["model"] = "text-embedding-3-small"

        sec_settings = SecuritySettings()
        sec_settings.__dict__["openai_api_key"] = "sk-test"

        embedder = create_embedder(emb_settings, sec_settings)
        assert isinstance(embedder, OpenAIEmbedder)

    def test_create_local_embedder(self):
        from core.config.settings import EmbeddingSettings, SecuritySettings
        from indexing.embedders.factory import create_embedder

        emb_settings = EmbeddingSettings()
        emb_settings.__dict__["provider"] = "local"
        emb_settings.__dict__["model"] = "all-MiniLM-L6-v2"
        emb_settings.__dict__["batch_size"] = 32

        sec_settings = SecuritySettings()

        embedder = create_embedder(emb_settings, sec_settings)
        assert isinstance(embedder, LocalEmbedder)

    def test_unknown_provider_raises(self):
        from core.config.settings import EmbeddingSettings, SecuritySettings
        from indexing.embedders.factory import create_embedder

        emb_settings = EmbeddingSettings()
        emb_settings.__dict__["provider"] = "unknown_provider"

        with pytest.raises(ValueError, match="ناشناخته"):
            create_embedder(emb_settings, SecuritySettings())

    def test_openai_without_api_key_raises(self):
        from core.config.settings import EmbeddingSettings, SecuritySettings
        from indexing.embedders.factory import create_embedder

        emb_settings = EmbeddingSettings()
        emb_settings.__dict__["provider"] = "openai"

        sec_settings = SecuritySettings()
        sec_settings.__dict__["openai_api_key"] = None

        with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
            create_embedder(emb_settings, sec_settings)
