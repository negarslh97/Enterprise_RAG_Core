"""
Unit Tests — Indexing Pipeline

تست ارکستراسیون کامل Chunking + Embedding + Storage با mock‌های ایزوله.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.models.domain import (
    Chunk, Document, DocumentStatus, Embedding, SourceType
)
from indexing.chunkers.recursive_chunker import RecursiveChunker
from indexing.pipeline import IndexingPipeline, IndexingResult


def _uid(): return str(uuid.uuid4())


def _make_doc(**kwargs) -> Document:
    defaults = dict(
        workspace_id=_uid(), tenant_id=_uid(),
        title="Test", source_type=SourceType.TXT,
        status=DocumentStatus.PROCESSING, tags=[],
    )
    defaults.update(kwargs)
    return Document(**defaults)


def _make_fake_embedder(dims: int = 1536):
    """یک IEmbedder mock می‌سازد."""
    embedder = AsyncMock()
    embedder.model_name = "test-model"
    embedder.dimensions = dims

    async def fake_embed(chunks):
        return [
            Embedding(
                chunk_id=c.chunk_id,
                vector=[0.1] * dims,
                model_name="test-model",
            )
            for c in chunks
        ]

    embedder.embed = fake_embed
    embedder.embed_query = AsyncMock(return_value=[0.1] * dims)
    return embedder


class TestIndexingPipeline:

    def _make_pipeline(self, chunker=None, embedder=None):
        session = AsyncMock()

        if chunker is None:
            chunker = RecursiveChunker(chunk_size=100, chunk_overlap=10)
        if embedder is None:
            embedder = _make_fake_embedder()

        pipeline = IndexingPipeline(
            session=session,
            chunker=chunker,
            embedder=embedder,
        )

        # Mock repositories
        pipeline._doc_repo = AsyncMock()
        pipeline._doc_repo.update_status = AsyncMock(return_value=True)

        pipeline._chunk_repo = AsyncMock()
        pipeline._vector_repo = AsyncMock()

        return pipeline

    @pytest.mark.asyncio
    async def test_index_document_success(self):
        """pipeline باید کامل اجرا شود و IndexingResult برگرداند."""
        pipeline = self._make_pipeline()
        doc = _make_doc()
        text = "This is a test document. " * 20

        # Mock bulk_create — chunk‌های ذخیره‌شده را برمی‌گرداند
        async def fake_bulk_create(chunks):
            return chunks

        pipeline._chunk_repo.bulk_create = fake_bulk_create
        pipeline._vector_repo.bulk_upsert = AsyncMock(return_value=5)

        result = await pipeline.index_document(doc, text)

        assert isinstance(result, IndexingResult)
        assert result.document_id == doc.document_id
        assert result.status == DocumentStatus.INDEXED
        assert result.chunk_count > 0
        assert result.embedding_count == result.chunk_count
        assert result.error is None

    @pytest.mark.asyncio
    async def test_index_document_updates_status_to_indexed(self):
        """پس از indexing موفق، status باید INDEXED شود."""
        pipeline = self._make_pipeline()
        doc = _make_doc()

        async def fake_bulk_create(chunks): return chunks
        pipeline._chunk_repo.bulk_create = fake_bulk_create
        pipeline._vector_repo.bulk_upsert = AsyncMock()

        await pipeline.index_document(doc, "Content. " * 30)

        pipeline._doc_repo.update_status.assert_called_once_with(
            doc.document_id,
            doc.tenant_id,
            DocumentStatus.INDEXED,
        )

    @pytest.mark.asyncio
    async def test_index_empty_text_fails(self):
        """متن خالی باید status=FAILED و count=0 بدهد."""
        pipeline = self._make_pipeline()
        doc = _make_doc()

        result = await pipeline.index_document(doc, "")

        assert result.status == DocumentStatus.FAILED
        assert result.chunk_count == 0
        assert result.error is not None

    @pytest.mark.asyncio
    async def test_embedding_failure_marks_failed(self):
        """خطا در embedding باید exception propagate کند و status=FAILED شود."""
        broken_embedder = AsyncMock()
        broken_embedder.model_name = "broken"
        broken_embedder.dimensions = 1536
        broken_embedder.embed = AsyncMock(side_effect=RuntimeError("API down"))

        pipeline = self._make_pipeline(embedder=broken_embedder)
        doc = _make_doc()

        async def fake_bulk_create(chunks): return chunks
        pipeline._chunk_repo.bulk_create = fake_bulk_create

        with pytest.raises(RuntimeError, match="API down"):
            await pipeline.index_document(doc, "Content. " * 30)

        # باید update_status با FAILED فراخوانی شده باشد
        pipeline._doc_repo.update_status.assert_called_with(
            doc.document_id,
            doc.tenant_id,
            DocumentStatus.FAILED,
        )

    @pytest.mark.asyncio
    async def test_embedding_count_mismatch_raises(self):
        """اگر تعداد embedding با chunk برابر نباشد باید RuntimeError بدهد."""
        bad_embedder = AsyncMock()
        bad_embedder.model_name = "bad"
        bad_embedder.dimensions = 1536

        async def mismatched_embed(chunks):
            # برمی‌گرداند کمتر از تعداد chunk‌ها
            return [
                Embedding(
                    chunk_id=chunks[0].chunk_id,
                    vector=[0.1] * 1536,
                    model_name="bad",
                )
            ] if chunks else []

        bad_embedder.embed = mismatched_embed
        pipeline = self._make_pipeline(embedder=bad_embedder)
        doc = _make_doc()

        async def fake_bulk_create(chunks): return chunks
        pipeline._chunk_repo.bulk_create = fake_bulk_create

        with pytest.raises((RuntimeError, Exception)):
            await pipeline.index_document(doc, "Content. " * 30)

    @pytest.mark.asyncio
    async def test_reindex_deletes_old_chunks(self):
        """reindex باید ابتدا chunk‌های قدیمی را حذف کند."""
        pipeline = self._make_pipeline()
        doc = _make_doc()

        pipeline._chunk_repo.delete_by_document = AsyncMock(return_value=5)

        async def fake_bulk_create(chunks): return chunks
        pipeline._chunk_repo.bulk_create = fake_bulk_create
        pipeline._vector_repo.bulk_upsert = AsyncMock()

        # reset برای update_status
        pipeline._doc_repo.update_status = AsyncMock(return_value=True)

        result = await pipeline.reindex_document(doc, "New content. " * 30)

        pipeline._chunk_repo.delete_by_document.assert_called_once_with(
            doc.document_id, doc.tenant_id
        )
        assert result.status == DocumentStatus.INDEXED

    @pytest.mark.asyncio
    async def test_chunk_ids_in_embeddings(self):
        """هر Embedding باید chunk_id متناظر Chunk خود را داشته باشد."""
        pipeline = self._make_pipeline()
        doc = _make_doc()

        received_chunk_ids = []

        async def capturing_embed(chunks):
            received_chunk_ids.extend([c.chunk_id for c in chunks])
            return [
                Embedding(
                    chunk_id=c.chunk_id,
                    vector=[0.1] * 1536,
                    model_name="test",
                )
                for c in chunks
            ]

        pipeline._embedder.embed = capturing_embed

        saved_chunks = []

        async def capturing_bulk_create(chunks):
            saved_chunks.extend(chunks)
            return chunks

        pipeline._chunk_repo.bulk_create = capturing_bulk_create
        pipeline._vector_repo.bulk_upsert = AsyncMock()

        await pipeline.index_document(doc, "Test content for chunks. " * 20)

        saved_ids = {c.chunk_id for c in saved_chunks}
        embedded_ids = set(received_chunk_ids)
        assert saved_ids == embedded_ids


# ---------------------------------------------------------------------------
# Chunker Factory Tests
# ---------------------------------------------------------------------------


class TestChunkerFactory:

    def test_create_recursive(self):
        from core.config.settings import ChunkingSettings
        from indexing.chunkers.factory import create_chunker

        settings = ChunkingSettings()
        settings.__dict__["strategy"] = "recursive"
        settings.__dict__["chunk_size"] = 512
        settings.__dict__["chunk_overlap"] = 64

        chunker = create_chunker(settings)
        assert isinstance(chunker, RecursiveChunker)
        assert chunker.strategy_name == "recursive"

    def test_create_semantic(self):
        from core.config.settings import ChunkingSettings
        from indexing.chunkers.factory import create_chunker
        from indexing.chunkers.semantic_chunker import SemanticChunker

        settings = ChunkingSettings()
        settings.__dict__["strategy"] = "semantic"
        settings.__dict__["chunk_size"] = 512
        settings.__dict__["chunk_overlap"] = 64

        chunker = create_chunker(settings)
        assert isinstance(chunker, SemanticChunker)

    def test_unknown_strategy_raises(self):
        from core.config.settings import ChunkingSettings
        from indexing.chunkers.factory import create_chunker

        settings = ChunkingSettings()
        settings.__dict__["strategy"] = "unknown_strategy"

        with pytest.raises(ValueError, match="ناشناخته"):
            create_chunker(settings)
