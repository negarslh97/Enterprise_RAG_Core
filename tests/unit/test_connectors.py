"""
Unit Tests — Connectors

تست connector‌ها با محتوای شبیه‌سازی‌شده.
هیچ فایل واقعی روی disk نیاز نیست.
"""

from __future__ import annotations

import io
import struct
import textwrap
import uuid

import pytest

from core.models.domain import DocumentStatus, SourceType
from ingestion.connectors.base_connector import BaseConnector
from ingestion.connectors.registry import ConnectorRegistry, get_connector_registry
from ingestion.connectors.txt_connector import APIConnector, HTMLConnector, TXTConnector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _uid() -> str:
    return str(uuid.uuid4())


BASE_METADATA = {
    "tenant_id": _uid(),
    "workspace_id": _uid(),
    "title": "Test Document",
    "tags": [],
}


# ---------------------------------------------------------------------------
# BaseConnector utilities
# ---------------------------------------------------------------------------


class TestBaseConnectorUtilities:

    def test_compute_checksum_consistency(self):
        """یک محتوا باید همیشه یک checksum یکسان تولید کند."""
        content = b"hello world"
        c1 = BaseConnector._compute_checksum(content)
        c2 = BaseConnector._compute_checksum(content)
        assert c1 == c2
        assert c1.startswith("sha256:")

    def test_compute_checksum_different_content(self):
        """محتوای متفاوت باید checksum متفاوت تولید کند."""
        c1 = BaseConnector._compute_checksum(b"content A")
        c2 = BaseConnector._compute_checksum(b"content B")
        assert c1 != c2

    def test_validate_metadata_missing_tenant(self):
        """tenant_id اجباری است."""
        with pytest.raises(ValueError, match="tenant_id"):
            BaseConnector._validate_metadata({"workspace_id": "ws1"})

    def test_validate_metadata_missing_workspace(self):
        """workspace_id اجباری است."""
        with pytest.raises(ValueError, match="workspace_id"):
            BaseConnector._validate_metadata({"tenant_id": "t1"})

    def test_validate_metadata_empty_tenant(self):
        """مقدار خالی برای tenant_id مجاز نیست."""
        with pytest.raises(ValueError):
            BaseConnector._validate_metadata({"tenant_id": "", "workspace_id": "ws1"})

    def test_validate_metadata_ok(self):
        """متادیتای معتبر نباید exception بدهد."""
        BaseConnector._validate_metadata({"tenant_id": "t1", "workspace_id": "ws1"})


# ---------------------------------------------------------------------------
# TXTConnector
# ---------------------------------------------------------------------------


class TestTXTConnector:

    @pytest.fixture
    def connector(self):
        return TXTConnector()

    def test_supported_extensions(self, connector):
        assert ".txt" in connector.supported_extensions
        assert ".md" in connector.supported_extensions

    def test_source_type(self, connector):
        assert connector.source_type == SourceType.TXT

    @pytest.mark.asyncio
    async def test_load_utf8(self, connector):
        """بارگذاری فایل UTF-8 ساده."""
        content = "سلام دنیا\nاین یک متن آزمایشی است.".encode("utf-8")
        doc = await connector.load(content, BASE_METADATA)
        assert doc.status == DocumentStatus.PENDING
        assert doc.source_type == SourceType.TXT
        assert doc.checksum is not None
        assert doc.checksum.startswith("sha256:")

    @pytest.mark.asyncio
    async def test_load_with_title_from_metadata(self, connector):
        """عنوان از metadata باید در Document باشد."""
        content = "متن نمونه برای تست.".encode("utf-8")
        metadata = {**BASE_METADATA, "title": "عنوان خاص"}
        doc = await connector.load(content, metadata)
        assert doc.title == "عنوان خاص"

    @pytest.mark.asyncio
    async def test_extract_utf8_text(self, connector):
        """استخراج متن UTF-8."""
        text = "این یک متن فارسی است."
        text_bytes, _ = await connector.extract_text_from_source(text.encode("utf-8"))
        assert text_bytes == text

    @pytest.mark.asyncio
    async def test_extract_latin1_fallback(self, connector):
        """متن latin-1 باید با fallback decode شود."""
        text = "café résumé"
        raw = text.encode("latin-1")
        extracted, _ = await connector.extract_text_from_source(raw)
        # باید decode شده باشد (ممکن است encoding تفاوت داشته باشد)
        assert len(extracted) > 0

    @pytest.mark.asyncio
    async def test_stream_yields_content(self, connector):
        """stream باید محتوا yield کند."""
        content = ("A" * 5000).encode("utf-8")  # بیش از یک chunk
        chunks = []
        async for chunk in connector.stream(content):
            chunks.append(chunk)
        assert len(chunks) > 0
        assert "".join(chunks) == "A" * 5000

    @pytest.mark.asyncio
    async def test_file_not_found(self, connector):
        """مسیر غیرموجود باید FileNotFoundError بدهد."""
        with pytest.raises(FileNotFoundError):
            await connector.load("/nonexistent/path/file.txt", BASE_METADATA)

    @pytest.mark.asyncio
    async def test_file_too_large(self, connector):
        """فایل بزرگ‌تر از MAX_FILE_SIZE_MB باید ValueError بدهد."""
        # شبیه‌سازی فایل ۶۰ مگابایتی
        oversized = b"x" * (60 * 1024 * 1024)
        with pytest.raises(ValueError, match="بزرگ‌تر"):
            await connector.load(oversized, BASE_METADATA)


# ---------------------------------------------------------------------------
# HTMLConnector
# ---------------------------------------------------------------------------


class TestHTMLConnector:

    @pytest.fixture
    def connector(self):
        return HTMLConnector()

    def test_supported_extensions(self, connector):
        assert ".html" in connector.supported_extensions
        assert ".htm" in connector.supported_extensions

    @pytest.mark.asyncio
    async def test_extract_simple_html(self, connector):
        """استخراج متن از HTML ساده."""
        html = """
        <html><body>
            <h1>عنوان اصلی</h1>
            <p>این یک پاراگراف است.</p>
            <script>alert('should be removed')</script>
        </body></html>
        """.encode("utf-8")

        text, _ = await connector.extract_text_from_source(html)
        assert "عنوان اصلی" in text
        assert "پاراگراف" in text
        assert "alert" not in text  # script حذف شده

    @pytest.mark.asyncio
    async def test_heading_hierarchy(self, connector):
        """heading‌ها باید با # نشانه‌گذاری شوند."""
        html = b"<h1>Title</h1><h2>Subtitle</h2><p>Content</p>"
        text, _ = await connector.extract_text_from_source(html)
        assert "# Title" in text
        assert "## Subtitle" in text


# ---------------------------------------------------------------------------
# APIConnector
# ---------------------------------------------------------------------------


class TestAPIConnector:

    @pytest.fixture
    def connector(self):
        return APIConnector()

    def test_source_type(self, connector):
        assert connector.source_type == SourceType.API

    @pytest.mark.asyncio
    async def test_extract_from_string(self, connector):
        """string مستقیم باید به‌درستی stream شود."""
        chunks = []
        async for chunk in connector.stream("متن خام API"):
            chunks.append(chunk)
        assert "".join(chunks) == "متن خام API"

    @pytest.mark.asyncio
    async def test_extract_from_bytes(self, connector):
        """bytes باید decode شوند."""
        content = "test content".encode("utf-8")
        text, _ = await connector.extract_text_from_source(content)
        assert text == "test content"


# ---------------------------------------------------------------------------
# ConnectorRegistry
# ---------------------------------------------------------------------------


class TestConnectorRegistry:

    @pytest.fixture
    def registry(self):
        return ConnectorRegistry()

    def test_get_pdf_connector(self, registry):
        from ingestion.connectors.pdf_connector import PDFConnector
        connector = registry.get_connector("report.pdf")
        assert isinstance(connector, PDFConnector)

    def test_get_connector_by_extension_only(self, registry):
        connector = registry.get_connector(".txt")
        assert isinstance(connector, TXTConnector)

    def test_get_docx_connector(self, registry):
        from ingestion.connectors.docx_connector import DOCXConnector
        connector = registry.get_connector("document.docx")
        assert isinstance(connector, DOCXConnector)

    def test_unsupported_extension_raises(self, registry):
        with pytest.raises(ValueError, match="پشتیبانی نمی‌شود"):
            registry.get_connector("file.xyz")

    def test_supported_extensions_list(self, registry):
        exts = registry.supported_extensions()
        assert ".pdf" in exts
        assert ".docx" in exts
        assert ".txt" in exts
        assert ".html" in exts

    def test_register_custom_connector(self, registry):
        """Connector سفارشی باید connector پیش‌فرض را override کند."""
        class CustomTXTConnector(TXTConnector):
            pass

        custom = CustomTXTConnector()
        registry.register(custom)
        assert isinstance(registry.get_connector(".txt"), CustomTXTConnector)

    def test_singleton_registry(self):
        """get_connector_registry باید همیشه یک instance برگرداند."""
        r1 = get_connector_registry()
        r2 = get_connector_registry()
        assert r1 is r2
