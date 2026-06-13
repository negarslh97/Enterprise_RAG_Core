"""
Metadata Extractor Processor — استخراج متادیتا از متن پاکسازی‌شده

این processor متادیتای ساختاری را از متن استخراج می‌کند
و Document را قبل از ذخیره‌سازی غنی‌تر می‌کند.

متادیتای استخراج‌شده:
  - تعداد کلمات و کاراکترها
  - تخمین تعداد صفحات
  - زبان (ساده — فارسی/انگلیسی)
  - تشخیص محتوای ساختاریافته (جدول، کد)
"""

from __future__ import annotations

import re

from core.interfaces.i_processor import IProcessor
from core.models.domain import Document


class MetadataExtractorProcessor(IProcessor):
    """
    Processor برای استخراج و غنی‌سازی متادیتای سند.

    این processor پس از TextCleanerProcessor اجرا می‌شود
    و اطلاعات آماری مفید را برای observability و جستجو استخراج می‌کند.
    """

    # تخمین تعداد کلمات در هر صفحه
    WORDS_PER_PAGE: int = 300

    # الگوهای تشخیص زبان
    _RE_PERSIAN_CHARS = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
    _RE_CODE_BLOCK = re.compile(r"```[\s\S]*?```|`[^`]+`")
    _RE_TABLE_ROW = re.compile(r"\|.+\|")

    async def process(
        self, document: Document, raw_text: str
    ) -> tuple[Document, str]:
        """
        متادیتا را از متن استخراج کرده و Document را به‌روز می‌کند.

        Args:
            document: Document domain object برای غنی‌سازی
            raw_text: متن پاکسازی‌شده (از TextCleanerProcessor)

        Returns:
            (document_enriched, raw_text) — متن بدون تغییر است
        """
        stats = self._extract_stats(raw_text)
        lang = self._detect_language(raw_text)
        content_types = self._detect_content_types(raw_text)

        # تگ‌های خودکار را به tags اضافه می‌کنیم
        auto_tags = self._build_auto_tags(lang, content_types, stats)
        existing_tags = list(document.tags or [])

        # تگ‌های تکراری را حذف می‌کنیم
        merged_tags = list(dict.fromkeys(existing_tags + auto_tags))

        # Document را با متادیتای جدید به‌روز می‌کنیم
        updated_document = document.model_copy(
            update={"tags": merged_tags}
        )

        return updated_document, raw_text

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_stats(self, text: str) -> dict:
        """آمار ساختاری متن را محاسبه می‌کند."""
        words = text.split()
        lines = text.split("\n")
        non_empty_lines = [l for l in lines if l.strip()]

        return {
            "char_count": len(text),
            "word_count": len(words),
            "line_count": len(non_empty_lines),
            "estimated_pages": max(1, len(words) // self.WORDS_PER_PAGE),
        }

    def _detect_language(self, text: str) -> str:
        """
        زبان غالب متن را تشخیص می‌دهد.

        از ratio کاراکترهای فارسی/عربی استفاده می‌کند.
        اگر بیش از ۲۰٪ کاراکترها فارسی/عربی باشند → fa
        در غیر این صورت → en
        """
        if not text:
            return "unknown"

        alpha_chars = [c for c in text if c.isalpha()]
        if not alpha_chars:
            return "unknown"

        persian_chars = self._RE_PERSIAN_CHARS.findall(text)
        persian_ratio = len(persian_chars) / len(alpha_chars)

        return "fa" if persian_ratio > 0.20 else "en"

    def _detect_content_types(self, text: str) -> list[str]:
        """
        نوع محتوای موجود در سند را تشخیص می‌دهد.

        Returns:
            لیست نوع محتواها: ["table", "code", "list"] و ...
        """
        types: list[str] = []

        if self._RE_CODE_BLOCK.search(text):
            types.append("code")

        if self._RE_TABLE_ROW.search(text):
            types.append("table")

        # تشخیص لیست‌های شماره‌دار یا نقطه‌دار
        list_pattern = re.compile(r"^[\s]*[-*•]\s+\w|^[\s]*\d+[.)]\s+\w", re.MULTILINE)
        if list_pattern.search(text):
            types.append("list")

        # تشخیص heading ساختاریافته
        heading_pattern = re.compile(r"^#{1,4}\s+\w", re.MULTILINE)
        if heading_pattern.search(text):
            types.append("structured")

        return types

    def _build_auto_tags(
        self, lang: str, content_types: list[str], stats: dict
    ) -> list[str]:
        """
        تگ‌های خودکار را بر اساس آنالیز می‌سازد.

        Args:
            lang:          زبان تشخیص‌داده‌شده
            content_types: انواع محتوا
            stats:         آمار متن

        Returns:
            لیست تگ‌های پیشنهادی
        """
        tags: list[str] = []

        if lang != "unknown":
            tags.append(f"lang:{lang}")

        for ct in content_types:
            tags.append(f"content:{ct}")

        # برچسب اندازه سند
        pages = stats.get("estimated_pages", 1)
        if pages <= 5:
            tags.append("size:small")
        elif pages <= 20:
            tags.append("size:medium")
        else:
            tags.append("size:large")

        return tags
