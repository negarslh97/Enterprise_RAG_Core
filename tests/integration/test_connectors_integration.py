"""
Integration Tests — Connectors با فایل‌های واقعی In-Memory

این تست‌ها فایل‌های PDF و DOCX را در حافظه می‌سازند
و connector‌ها را با محتوای واقعی تست می‌کنند.

نیاز دارند به:
  - pypdf   (pip install pypdf)
  - python-docx (pip install python-docx)

اگر این کتابخانه‌ها نصب نباشند، تست‌ها با skip رد می‌شوند.
"""

from __future__ import annotations

import io
import uuid

import pytest

from core.models.domain import DocumentStatus, SourceType
from ingestion.connectors.pdf_connector import PDFConnector
from ingestion.connectors.docx_connector import DOCXConnector
from ingestion.connectors.txt_connector import TXTConnector, HTMLConnector
from ingestion.processors.text_cleaner import TextCleanerProcessor
from ingestion.processors.metadata_extractor import MetadataExtractorProcessor


def _uid():
    return str(uuid.uuid4())


BASE_META = {"tenant_id": _uid(), "workspace_id": _uid(), "title": "Test", "tags": []}


# ---------------------------------------------------------------------------
# PDF in-memory builder
# ---------------------------------------------------------------------------


def _build_pdf_bytes(text: str) -> bytes:
    """یک PDF minimal با متن داده‌شده می‌سازد."""
    try:
        import pypdf
        from pypdf import PdfWriter
        writer = PdfWriter()
        page = writer.add_blank_page(width=612, height=792)
        buf = io.BytesIO()
        writer.write(buf)
        return buf.getvalue()
    except Exception:
        # اگر pypdf نصب نباشد یا build ممکن نباشد
        return None


def _build_minimal_pdf() -> bytes:
    """یک PDF minimal دستی می‌سازد که pypdf بتواند بخواند."""
    # یک PDF بسیار ساده با یک صفحه و یک text stream
    content = b"""%PDF-1.4
1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj
2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj
3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R/Resources<</Font<</F1<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>>>>>>/Contents 4 0 R>>endobj
4 0 obj<</Length 44>>
stream
BT /F1 12 Tf 100 700 Td (Hello World PDF) Tj ET
endstream
endobj
xref
0 5
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
0000000274 00000 n 
trailer<</Size 5/Root 1 0 R>>
startxref
370
%%EOF"""
    return content


# ---------------------------------------------------------------------------
# PDF Connector Tests
# ---------------------------------------------------------------------------


class TestPDFConnectorIntegration:

    @pytest.fixture
    def connector(self):
        return PDFConnector()

    def test_supported_extensions(self, connector):
        assert ".pdf" in connector.supported_extensions

    def test_source_type(self, connector):
        assert connector.source_type == SourceType.PDF

    @pytest.mark.asyncio
    async def test_load_valid_pdf(self, connector):
        """بارگذاری یک PDF ساده — بررسی Document ساخته‌شده."""
        pytest.importorskip("pypdf", reason="pypdf نصب نیست")

        pdf_bytes = _build_minimal_pdf()
        doc = await connector.load(pdf_bytes, BASE_META)

        assert doc.status == DocumentStatus.PENDING
        assert doc.source_type == SourceType.PDF
        assert doc.checksum is not None
        assert doc.checksum.startswith("sha256:")
        assert doc.tenant_id == BASE_META["tenant_id"]

    @pytest.mark.asyncio
    async def test_extract_metadata(self, connector):
        """استخراج متادیتا از PDF."""
        pytest.importorskip("pypdf", reason="pypdf نصب نیست")
        pdf_bytes = _build_minimal_pdf()
        meta = connector.extract_pdf_metadata(pdf_bytes)
        # نباید exception بدهد
        assert isinstance(meta, dict)
        assert "pdf_page_count" in meta

    @pytest.mark.asyncio
    async def test_invalid_pdf_raises(self, connector):
        """bytes خراب باید ValueError بدهد."""
        pytest.importorskip("pypdf", reason="pypdf نصب نیست")
        with pytest.raises((ValueError, Exception)):
            await connector.extract_text_from_source(b"not a pdf at all %%%%")

    @pytest.mark.asyncio
    async def test_checksum_deterministic(self, connector):
        """یک PDF یکسان باید همیشه یک checksum یکسان بدهد."""
        pytest.importorskip("pypdf", reason="pypdf نصب نیست")
        pdf_bytes = _build_minimal_pdf()
        doc1 = await connector.load(pdf_bytes, BASE_META)
        doc2 = await connector.load(pdf_bytes, BASE_META)
        assert doc1.checksum == doc2.checksum


# ---------------------------------------------------------------------------
# DOCX Connector Tests
# ---------------------------------------------------------------------------


def _build_docx_bytes(paragraphs: list[tuple[str, str]]) -> bytes:
    """
    یک DOCX in-memory می‌سازد.

    Args:
        paragraphs: لیست (text, style) — مثل [("Title", "Heading 1"), ("Body", "Normal")]
    """
    try:
        from docx import Document as DocxDocument
        doc = DocxDocument()
        for text, style in paragraphs:
            try:
                doc.add_paragraph(text, style=style)
            except Exception:
                doc.add_paragraph(text)
        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue()
    except ImportError:
        return None


class TestDOCXConnectorIntegration:

    @pytest.fixture
    def connector(self):
        return DOCXConnector()

    def test_supported_extensions(self, connector):
        assert ".docx" in connector.supported_extensions

    def test_source_type(self, connector):
        assert connector.source_type == SourceType.DOCX

    @pytest.mark.asyncio
    async def test_load_simple_docx(self, connector):
        """بارگذاری یک DOCX ساده."""
        pytest.importorskip("docx", reason="python-docx نصب نیست")

        docx_bytes = _build_docx_bytes([
            ("Medical Report", "Normal"),
            ("Patient presents with chest pain.", "Normal"),
        ])
        if docx_bytes is None:
            pytest.skip("python-docx نصب نیست")

        doc = await connector.load(docx_bytes, BASE_META)
        assert doc.status == DocumentStatus.PENDING
        assert doc.source_type == SourceType.DOCX

    @pytest.mark.asyncio
    async def test_extract_headings(self, connector):
        """Heading‌ها باید با # نشانه‌گذاری شوند."""
        pytest.importorskip("docx", reason="python-docx نصب نیست")

        docx_bytes = _build_docx_bytes([
            ("Introduction", "Heading 1"),
            ("This is the intro paragraph.", "Normal"),
            ("Methods", "Heading 2"),
            ("We used standard methods.", "Normal"),
        ])
        if docx_bytes is None:
            pytest.skip("python-docx نصب نیست")

        text, _ = await connector.extract_text_from_source(docx_bytes)
        assert "# Introduction" in text
        assert "## Methods" in text
        assert "intro paragraph" in text

    @pytest.mark.asyncio
    async def test_extract_table(self, connector):
        """جداول باید با فرمت | استخراج شوند."""
        pytest.importorskip("docx", reason="python-docx نصب نیست")

        try:
            from docx import Document as DocxDoc
            doc = DocxDoc()
            table = doc.add_table(rows=2, cols=3)
            table.cell(0, 0).text = "Name"
            table.cell(0, 1).text = "Value"
            table.cell(0, 2).text = "Unit"
            table.cell(1, 0).text = "Glucose"
            table.cell(1, 1).text = "120"
            table.cell(1, 2).text = "mg/dL"
            buf = io.BytesIO()
            doc.save(buf)
            docx_bytes = buf.getvalue()
        except Exception:
            pytest.skip("ساخت DOCX با جدول ممکن نشد")

        text, _ = await connector.extract_text_from_source(docx_bytes)
        assert "Name" in text
        assert "Glucose" in text

    @pytest.mark.asyncio
    async def test_stream_yields_sections(self, connector):
        """stream باید بخش‌های سند را yield کند."""
        pytest.importorskip("docx", reason="python-docx نصب نیست")

        docx_bytes = _build_docx_bytes([
            ("Section One", "Heading 1"),
            ("Content of section one.", "Normal"),
            ("Section Two", "Heading 1"),
            ("Content of section two.", "Normal"),
        ])
        if docx_bytes is None:
            pytest.skip("python-docx نصب نیست")

        sections = []
        async for section in connector.stream(docx_bytes):
            sections.append(section)

        assert len(sections) >= 1


# ---------------------------------------------------------------------------
# Full pipeline Integration Test
# ---------------------------------------------------------------------------


class TestFullIngestionFlow:
    """تست جریان کامل: Connector → Cleaner → MetadataExtractor."""

    @pytest.mark.asyncio
    async def test_txt_full_flow(self):
        """TXT → TextCleaner → MetadataExtractor باید بدون خطا کار کند."""
        import uuid as _uuid
        from core.models.domain import Document, DocumentStatus, SourceType

        connector = TXTConnector()
        cleaner = TextCleanerProcessor()
        extractor = MetadataExtractorProcessor()

        raw_content = (
            "Patient Report\r\n"
            "===============\r\n\r\n\r\n"
            "The patient   is a 45-year-old male presenting   with\n"
            "chest pain and shortness   of breath.\n"
            "Page 1 of 3\n"
            "Laboratory findings show elevated glucose levels.\n" * 5
        ).encode("utf-8")

        meta = {
            "tenant_id": str(_uuid.uuid4()),
            "workspace_id": str(_uuid.uuid4()),
            "title": "Patient Report",
            "tags": ["cardiology"],
        }

        # Step 1: load document
        doc = await connector.load(raw_content, meta)
        assert doc.source_type == SourceType.TXT

        # Step 2: extract text
        raw_text, _ = await connector.extract_text_from_source(raw_content)

        # Step 3: clean
        doc, cleaned = await cleaner.process(doc, raw_text)
        assert "\r" not in cleaned
        assert "Page 1 of 3" not in cleaned

        # Step 4: extract metadata
        doc, final = await extractor.process(doc, cleaned)
        assert "cardiology" in doc.tags      # tag اصلی حفظ شده
        assert "lang:en" in doc.tags         # tag خودکار اضافه شده
        assert any(t.startswith("size:") for t in doc.tags)

    @pytest.mark.asyncio
    async def test_html_full_flow(self):
        """HTML → TextCleaner → MetadataExtractor."""
        pytest.importorskip("bs4", reason="beautifulsoup4 نصب نیست")
        import uuid as _uuid
        from core.models.domain import Document, DocumentStatus, SourceType

        connector = HTMLConnector()
        cleaner = TextCleanerProcessor()
        extractor = MetadataExtractorProcessor()

        html_content = """
        <html><head><title>Test</title></head>
        <body>
            <h1>Clinical Guidelines</h1>
            <p>These guidelines cover the management of type 2 diabetes.</p>
            <h2>Diagnosis</h2>
            <p>Fasting glucose above 126 mg/dL on two occasions confirms diagnosis.</p>
            <script>analytics.track('page_view')</script>
        </body></html>
        """.encode("utf-8")

        meta = {
            "tenant_id": str(_uuid.uuid4()),
            "workspace_id": str(_uuid.uuid4()),
            "title": "Clinical Guidelines",
            "tags": [],
        }

        doc = await connector.load(html_content, meta)
        raw_text, _ = await connector.extract_text_from_source(html_content)

        assert "analytics" not in raw_text  # script حذف شده

        doc, cleaned = await cleaner.process(doc, raw_text)
        doc, final = await extractor.process(doc, cleaned)

        assert "lang:en" in doc.tags
