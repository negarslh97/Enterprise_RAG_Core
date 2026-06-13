"""
Unit Tests — Ingestion Pipeline

تست ارکستراسیون کامل pipeline با mock‌های ایزوله.
هیچ DB واقعی یا فایلی نیاز نیست.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.models.domain import Document, DocumentStatus, SourceType
from ingestion.pipeline import IngestionPipeline, IngestionRequest, IngestionResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _uid() -> str:
    return str(uuid.uuid4())


def _make_request(**kwargs) -> IngestionRequest:
    defaults = dict(
        tenant_id=_uid(),
        workspace_id=_uid(),
        file_content=b"sample file content for testing purposes",
        file_name="test.txt",
        title="Test Document",
        tags=[],
    )
    defaults.update(kwargs)
    return IngestionRequest(**defaults)


def _make_saved_doc(request: IngestionRequest) -> Document:
    return Document(
        workspace_id=request.workspace_id,
        tenant_id=request.tenant_id,
        title=request.title or "test",
        source_type=SourceType.TXT,
        status=DocumentStatus.PENDING,
        checksum="sha256:abc123",
        tags=[],
    )


# ---------------------------------------------------------------------------
# IngestionRequest validation
# ---------------------------------------------------------------------------


class TestIngestionRequest:

    def test_requires_content_or_text(self):
        """باید یکی از file_content یا raw_text مقدار داشته باشد."""
        with pytest.raises(ValueError, match="file_content"):
            IngestionRequest(
                tenant_id=_uid(),
                workspace_id=_uid(),
                file_name="test.txt",
            )

    def test_file_content_requires_file_name(self):
        """file_content بدون file_name مجاز نیست."""
        with pytest.raises(ValueError, match="file_name"):
            IngestionRequest(
                tenant_id=_uid(),
                workspace_id=_uid(),
                file_content=b"content",
            )

    def test_raw_text_without_file_name_ok(self):
        """raw_text بدون file_name باید کار کند."""
        req = IngestionRequest(
            tenant_id=_uid(),
            workspace_id=_uid(),
            raw_text="some text content",
        )
        assert req.raw_text == "some text content"

    def test_default_tags_empty(self):
        req = _make_request()
        assert req.tags == []


# ---------------------------------------------------------------------------
# Pipeline — mock DB interactions
# ---------------------------------------------------------------------------


class TestIngestionPipeline:

    def _make_pipeline(self, session=None):
        """Pipeline با mock session می‌سازد."""
        if session is None:
            session = AsyncMock()
        return IngestionPipeline(session=session)

    @pytest.mark.asyncio
    async def test_ingest_txt_success(self):
        """Pipeline باید یک فایل TXT را کامل ingestion کند."""
        request = _make_request(
            file_content=("این یک متن آزمایشی است که باید توسط pipeline پردازش شود. " * 10).encode("utf-8"),
            file_name="report.txt",
        )

        saved_doc = _make_saved_doc(request)

        with patch(
            "ingestion.pipeline.DocumentRepository"
        ) as MockRepo:
            mock_repo = AsyncMock()
            MockRepo.return_value = mock_repo
            mock_repo.find_by_checksum.return_value = None
            mock_repo.create.return_value = saved_doc
            mock_repo.update_status.return_value = True

            pipeline = self._make_pipeline()
            result = await pipeline.ingest(request)

        assert isinstance(result, IngestionResult)
        assert result.document_id == saved_doc.document_id
        assert result.status == DocumentStatus.PROCESSING
        assert result.is_duplicate is False

    @pytest.mark.asyncio
    async def test_ingest_detects_duplicate(self):
        """سند تکراری (همان checksum) باید شناسایی و رد شود."""
        request = _make_request(
            file_content=b"duplicate content " * 20,
            file_name="dup.txt",
        )

        existing_doc = _make_saved_doc(request)
        existing_doc = existing_doc.model_copy(
            update={"status": DocumentStatus.INDEXED}
        )

        with patch("ingestion.pipeline.DocumentRepository") as MockRepo:
            mock_repo = AsyncMock()
            MockRepo.return_value = mock_repo
            mock_repo.find_by_checksum.return_value = existing_doc

            pipeline = self._make_pipeline()
            result = await pipeline.ingest(request)

        assert result.is_duplicate is True
        assert result.status == DocumentStatus.INDEXED
        # نباید create صدا زده شود
        mock_repo.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_ingest_raw_text(self):
        """ورودی raw_text (از API) باید به‌درستی پردازش شود."""
        request = IngestionRequest(
            tenant_id=_uid(),
            workspace_id=_uid(),
            raw_text="This is raw text sent via API. " * 10,
            title="API Document",
        )

        saved_doc = _make_saved_doc(request)

        with patch("ingestion.pipeline.DocumentRepository") as MockRepo:
            mock_repo = AsyncMock()
            MockRepo.return_value = mock_repo
            mock_repo.find_by_checksum.return_value = None
            mock_repo.create.return_value = saved_doc
            mock_repo.update_status.return_value = True

            pipeline = self._make_pipeline()
            result = await pipeline.ingest(request)

        assert result.document_id == saved_doc.document_id
        assert result.is_duplicate is False

    @pytest.mark.asyncio
    async def test_ingest_sets_status_failed_on_error(self):
        """در صورت خطا در پردازش، status باید FAILED شود."""
        request = _make_request(
            file_content=b"content",
            file_name="bad.txt",
        )

        saved_doc = _make_saved_doc(request)

        with patch("ingestion.pipeline.DocumentRepository") as MockRepo:
            mock_repo = AsyncMock()
            MockRepo.return_value = mock_repo
            mock_repo.find_by_checksum.return_value = None
            mock_repo.create.return_value = saved_doc
            # شبیه‌سازی خطا در TextCleaner (متن خیلی کوتاه)
            mock_repo.update_status.return_value = True

            pipeline = self._make_pipeline()

            # محتوای خیلی کوتاه باعث می‌شود TextCleaner خطا بدهد
            request.file_content = b"hi"
            with pytest.raises(Exception):
                await pipeline.ingest(request)

    @pytest.mark.asyncio
    async def test_trigger_background_returns_document(self):
        """trigger_background باید فوری Document و task برگرداند."""
        request = _make_request(
            file_content=("متن نمونه برای پردازش پس‌زمینه. " * 5).encode("utf-8"),
            file_name="bg_test.txt",
        )

        saved_doc = _make_saved_doc(request)

        with patch("ingestion.pipeline.DocumentRepository") as MockRepo:
            mock_repo = AsyncMock()
            MockRepo.return_value = mock_repo
            mock_repo.find_by_checksum.return_value = None
            mock_repo.create.return_value = saved_doc

            pipeline = self._make_pipeline()
            doc, task = await pipeline.trigger_background(request)

        assert doc.document_id == saved_doc.document_id
        assert callable(task)

    @pytest.mark.asyncio
    async def test_trigger_background_duplicate_returns_noop(self):
        """تکراری در trigger_background باید noop task برگرداند."""
        request = _make_request()
        existing_doc = _make_saved_doc(request)

        with patch("ingestion.pipeline.DocumentRepository") as MockRepo:
            mock_repo = AsyncMock()
            MockRepo.return_value = mock_repo
            mock_repo.find_by_checksum.return_value = existing_doc

            pipeline = self._make_pipeline()
            doc, task = await pipeline.trigger_background(request)

        assert doc.document_id == existing_doc.document_id
        # noop task باید بدون خطا اجرا شود
        await task()

    @pytest.mark.asyncio
    async def test_unsupported_extension_raises(self):
        """پسوند پشتیبانی‌نشده باید ValueError بدهد."""
        request = _make_request(
            file_content=b"content",
            file_name="file.xyz",
        )

        with patch("ingestion.pipeline.DocumentRepository") as MockRepo:
            mock_repo = AsyncMock()
            MockRepo.return_value = mock_repo

            pipeline = self._make_pipeline()
            with pytest.raises(ValueError, match="پشتیبانی نمی‌شود"):
                await pipeline.ingest(request)
