"""
Text Cleaner Processor — پاکسازی و نرمال‌سازی متن خام

این processor مسئول تبدیل متن خام استخراج‌شده از connector
به متن تمیز و یکنواخت است که برای chunking آماده باشد.

عملیات پاکسازی (به‌ترتیب اجرا):
  ۱. حذف کاراکترهای کنترلی (null byte و ...)
  ۲. نرمال‌سازی Unicode (NFC)
  ۳. نرمال‌سازی خطوط جدید (CRLF → LF)
  ۴. حذف whitespace اضافه (چند space پشت سر هم)
  ۵. حذف خطوط خالی پشت سر هم (بیش از ۲)
  ۶. حذف header/footer تکراری (heuristic)
  ۷. Trim ابتدا و انتها
"""

from __future__ import annotations

import re
import unicodedata

from core.interfaces.i_processor import IProcessor
from core.models.domain import Document


class TextCleanerProcessor(IProcessor):
    """
    Processor برای پاکسازی و نرمال‌سازی متن خام.

    این کلاس پیاده‌سازی IProcessor است و در pipeline
    بلافاصله پس از connector اجرا می‌شود.
    """

    # حداقل طول متن قابل قبول (کمتر از این احتمالاً نویز است)
    MIN_TEXT_LENGTH: int = 50

    # الگوهای regex برای پاکسازی
    _RE_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
    _RE_MULTIPLE_SPACES = re.compile(r"[ \t]+")
    _RE_MULTIPLE_NEWLINES = re.compile(r"\n{3,}")
    _RE_TRAILING_SPACES = re.compile(r"[ \t]+$", re.MULTILINE)
    # الگوی شماره صفحه — مثل "Page 1 of 10" یا "صفحه ۱"
    _RE_PAGE_NUMBER = re.compile(
        r"(?:page\s+\d+\s+of\s+\d+|صفحه\s+[\d۰-۹]+)",
        re.IGNORECASE,
    )

    async def process(
        self, document: Document, raw_text: str
    ) -> tuple[Document, str]:
        """
        متن خام را پاکسازی می‌کند.

        Args:
            document: Document domain object (بدون تغییر برمی‌گردد)
            raw_text: متن خام از connector

        Returns:
            (document, cleaned_text) — document بدون تغییر، متن پاکسازی‌شده

        Raises:
            ValueError: اگر متن پس از پاکسازی خیلی کوتاه باشد
        """
        if not raw_text or not raw_text.strip():
            raise ValueError(
                f"متن خام برای سند '{document.title}' خالی است"
            )

        cleaned = raw_text

        # ۱. نرمال‌سازی Unicode (NFC: اشکال ترکیبی را یکپارچه می‌کند)
        cleaned = unicodedata.normalize("NFC", cleaned)

        # ۲. حذف کاراکترهای کنترلی (null byte، bell و ...)
        cleaned = self._RE_CONTROL_CHARS.sub("", cleaned)

        # ۳. نرمال‌سازی line ending
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

        # ۴. حذف whitespace اضافی در هر خط
        cleaned = self._RE_MULTIPLE_SPACES.sub(" ", cleaned)

        # ۵. حذف trailing spaces از انتهای هر خط
        cleaned = self._RE_TRAILING_SPACES.sub("", cleaned)

        # ۶. حذف شماره صفحه‌ها
        cleaned = self._RE_PAGE_NUMBER.sub("", cleaned)

        # ۷. کاهش خطوط خالی متوالی به حداکثر ۲
        cleaned = self._RE_MULTIPLE_NEWLINES.sub("\n\n", cleaned)

        # ۸. Trim کلی
        cleaned = cleaned.strip()

        # اعتبارسنجی نهایی
        if len(cleaned) < self.MIN_TEXT_LENGTH:
            raise ValueError(
                f"متن پس از پاکسازی خیلی کوتاه است ({len(cleaned)} کاراکتر) "
                f"برای سند '{document.title}'"
            )

        return document, cleaned

    @staticmethod
    def estimate_token_count(text: str) -> int:
        """
        تخمین تعداد توکن‌ها بدون نیاز به tokenizer.

        هر ۴ کاراکتر تقریباً ۱ توکن است (قاعده سرانگشتی OpenAI).
        برای محاسبه دقیق از tiktoken در لایه chunking استفاده می‌شود.

        Args:
            text: متن ورودی

        Returns:
            تخمین تعداد توکن
        """
        return max(1, len(text) // 4)
