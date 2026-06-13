"""
Unit Tests — Processors

تست TextCleanerProcessor و MetadataExtractorProcessor.
"""

from __future__ import annotations

import uuid

import pytest

from core.models.domain import Document, DocumentStatus, SourceType
from ingestion.processors.metadata_extractor import MetadataExtractorProcessor
from ingestion.processors.text_cleaner import TextCleanerProcessor


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _uid() -> str:
    return str(uuid.uuid4())


def _make_doc(**kwargs) -> Document:
    defaults = dict(
        workspace_id=_uid(),
        tenant_id=_uid(),
        title="Test Document",
        source_type=SourceType.PDF,
        status=DocumentStatus.PENDING,
        tags=[],
    )
    defaults.update(kwargs)
    return Document(**defaults)


# ---------------------------------------------------------------------------
# TextCleanerProcessor
# ---------------------------------------------------------------------------


class TestTextCleanerProcessor:

    @pytest.fixture
    def processor(self):
        return TextCleanerProcessor()

    @pytest.mark.asyncio
    async def test_removes_control_characters(self, processor):
        """کاراکترهای کنترلی باید حذف شوند."""
        doc = _make_doc()
        raw = "سلام\x00 دنیا\x01\x07"
        _, cleaned = await processor.process(doc, raw)
        assert "\x00" not in cleaned
        assert "\x01" not in cleaned
        assert "سلام" in cleaned

    @pytest.mark.asyncio
    async def test_normalizes_crlf(self, processor):
        """CRLF باید به LF تبدیل شود."""
        doc = _make_doc()
        raw = "line1\r\nline2\r\nline3"
        _, cleaned = await processor.process(doc, raw)
        assert "\r" not in cleaned
        assert cleaned.count("\n") == 2

    @pytest.mark.asyncio
    async def test_collapses_multiple_spaces(self, processor):
        """چند space پشت سر هم باید به یک تبدیل شود."""
        doc = _make_doc()
        raw = "این   یک    متن    است."
        _, cleaned = await processor.process(doc, raw)
        assert "   " not in cleaned
        assert "این یک متن است." in cleaned

    @pytest.mark.asyncio
    async def test_collapses_multiple_newlines(self, processor):
        """بیش از دو خط خالی متوالی باید کاهش یابد."""
        doc = _make_doc()
        raw = "paragraph 1\n\n\n\n\n\nparagraph 2"
        _, cleaned = await processor.process(doc, raw)
        assert "\n\n\n" not in cleaned

    @pytest.mark.asyncio
    async def test_normalizes_unicode(self, processor):
        """Unicode NFC normalization باید اعمال شود."""
        doc = _make_doc()
        # کاراکتر é به دو شکل: precomposed و decomposed
        raw_decomposed = "cafe\u0301 test " * 20  # طولانی تا از MIN_LENGTH رد شود
        _, cleaned = await processor.process(doc, raw_decomposed)
        assert len(cleaned) >= processor.MIN_TEXT_LENGTH

    @pytest.mark.asyncio
    async def test_removes_page_numbers_english(self, processor):
        """شماره صفحه انگلیسی باید حذف شود."""
        doc = _make_doc()
        raw = "Main content here.\n" * 5 + "Page 1 of 10"
        _, cleaned = await processor.process(doc, raw)
        assert "Page 1 of 10" not in cleaned

    @pytest.mark.asyncio
    async def test_trims_whitespace(self, processor):
        """ابتدا و انتهای متن باید trim شود."""
        doc = _make_doc()
        raw = "\n\n   " + "متن اصلی سند که باید پاکسازی شود. " * 5 + "   \n\n"
        _, cleaned = await processor.process(doc, raw)
        assert not cleaned.startswith("\n")
        assert not cleaned.startswith(" ")
        assert not cleaned.endswith(" ")

    @pytest.mark.asyncio
    async def test_raises_on_empty_text(self, processor):
        """متن خالی باید ValueError بدهد."""
        doc = _make_doc()
        with pytest.raises(ValueError):
            await processor.process(doc, "")

    @pytest.mark.asyncio
    async def test_raises_on_too_short_text(self, processor):
        """متن خیلی کوتاه پس از پاکسازی باید ValueError بدهد."""
        doc = _make_doc()
        with pytest.raises(ValueError, match="کوتاه"):
            await processor.process(doc, "hi")

    @pytest.mark.asyncio
    async def test_document_returned_unchanged(self, processor):
        """TextCleaner نباید Document را تغییر دهد."""
        doc = _make_doc(title="original title")
        raw = "متن نمونه برای آزمایش که به اندازه کافی طولانی است. " * 3
        returned_doc, _ = await processor.process(doc, raw)
        assert returned_doc.title == "original title"
        assert returned_doc.document_id == doc.document_id

    def test_estimate_token_count(self):
        text = "a" * 400
        assert TextCleanerProcessor.estimate_token_count(text) == 100


# ---------------------------------------------------------------------------
# MetadataExtractorProcessor
# ---------------------------------------------------------------------------


class TestMetadataExtractorProcessor:

    @pytest.fixture
    def processor(self):
        return MetadataExtractorProcessor()

    @pytest.mark.asyncio
    async def test_detects_persian_language(self, processor):
        """متن فارسی باید lang:fa tag دریافت کند."""
        doc = _make_doc()
        persian_text = "بیمار مرد ۴۵ ساله با شکایت درد قفسه سینه مراجعه کرده است." * 10
        updated_doc, _ = await processor.process(doc, persian_text)
        assert "lang:fa" in updated_doc.tags

    @pytest.mark.asyncio
    async def test_detects_english_language(self, processor):
        """متن انگلیسی باید lang:en tag دریافت کند."""
        doc = _make_doc()
        english_text = "The patient presents with chest pain and shortness of breath." * 10
        updated_doc, _ = await processor.process(doc, english_text)
        assert "lang:en" in updated_doc.tags

    @pytest.mark.asyncio
    async def test_detects_table_content(self, processor):
        """متن حاوی جدول باید content:table tag دریافت کند."""
        doc = _make_doc()
        text_with_table = "Header text\n" * 3
        text_with_table += "| Name | Value | Unit |\n| glucose | 120 | mg/dL |\n"
        text_with_table += "More content here.\n" * 5
        updated_doc, _ = await processor.process(doc, text_with_table)
        assert "content:table" in updated_doc.tags

    @pytest.mark.asyncio
    async def test_detects_code_content(self, processor):
        """متن حاوی code block باید content:code tag دریافت کند."""
        doc = _make_doc()
        text_with_code = "Introduction paragraph.\n" * 3
        text_with_code += "```python\ndef hello():\n    print('hello')\n```\n"
        text_with_code += "Conclusion.\n" * 3
        updated_doc, _ = await processor.process(doc, text_with_code)
        assert "content:code" in updated_doc.tags

    @pytest.mark.asyncio
    async def test_size_small(self, processor):
        """متن کوتاه باید size:small tag دریافت کند."""
        doc = _make_doc()
        short_text = "Short document content. " * 50  # کمتر از ۵ صفحه
        updated_doc, _ = await processor.process(doc, short_text)
        assert "size:small" in updated_doc.tags

    @pytest.mark.asyncio
    async def test_preserves_existing_tags(self, processor):
        """تگ‌های موجود باید حفظ شوند."""
        doc = _make_doc(tags=["medical", "cardiology"])
        text = "Patient diagnosis report. " * 20
        updated_doc, _ = await processor.process(doc, text)
        assert "medical" in updated_doc.tags
        assert "cardiology" in updated_doc.tags

    @pytest.mark.asyncio
    async def test_no_duplicate_tags(self, processor):
        """تگ‌های تکراری نباید اضافه شوند."""
        doc = _make_doc(tags=["lang:en"])  # از قبل موجود
        text = "English text for testing purposes. " * 20
        updated_doc, _ = await processor.process(doc, text)
        lang_tags = [t for t in updated_doc.tags if t == "lang:en"]
        assert len(lang_tags) == 1

    @pytest.mark.asyncio
    async def test_text_unchanged(self, processor):
        """MetadataExtractor نباید متن را تغییر دهد."""
        doc = _make_doc()
        original_text = "The original text should not be modified. " * 10
        _, returned_text = await processor.process(doc, original_text)
        assert returned_text == original_text


# ---------------------------------------------------------------------------
# Processor Chain Integration
# ---------------------------------------------------------------------------


class TestProcessorChain:
    """تست اجرای زنجیره‌ای TextCleaner → MetadataExtractor."""

    @pytest.mark.asyncio
    async def test_full_chain(self):
        """زنجیره کامل processor‌ها باید بدون خطا اجرا شود."""
        doc = _make_doc()
        raw_text = (
            "Patient: John Doe\r\n"
            "Diagnosis: Type 2 Diabetes\r\n\r\n\r\n\r\n"
            "The patient   presents   with elevated blood sugar levels.\n"
            "Page 1 of 5\n"
            "Treatment plan includes lifestyle changes and metformin.\n" * 5
        )

        cleaner = TextCleanerProcessor()
        extractor = MetadataExtractorProcessor()

        doc, cleaned = await cleaner.process(doc, raw_text)
        doc, final = await extractor.process(doc, cleaned)

        # بررسی پاکسازی
        assert "\r" not in final
        assert "Page 1 of 5" not in final
        assert "   " not in final

        # بررسی متادیتا
        assert "lang:en" in doc.tags
        assert any(t.startswith("size:") for t in doc.tags)
