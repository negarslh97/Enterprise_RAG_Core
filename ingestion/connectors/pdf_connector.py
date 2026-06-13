"""
PDF Connector — استخراج متن از فایل‌های PDF

از کتابخانه pypdf استفاده می‌کند که pure Python است و نیاز به
ابزار سیستمی (مثل poppler) ندارد.

محدودیت‌های شناخته‌شده:
  - PDF های scan‌شده (تصویری) متن قابل استخراج ندارند
  - جداول پیچیده ممکن است درست استخراج نشوند
  - در Phase 11 (Medical Plugin) می‌توان OCR را اضافه کرد
"""

from __future__ import annotations

import io
from typing import AsyncIterator

from core.models.domain import SourceType
from ingestion.connectors.base_connector import BaseConnector


class PDFConnector(BaseConnector):
    """
    Connector برای فایل‌های PDF.

    از pypdf برای استخراج متن صفحه به صفحه استفاده می‌کند.
    متادیتای PDF (عنوان، نویسنده، موضوع) نیز استخراج می‌شود.
    """

    @property
    def supported_extensions(self) -> list[str]:
        return [".pdf"]

    @property
    def source_type(self) -> SourceType:
        return SourceType.PDF

    async def _extract_text(self, raw_bytes: bytes, file_name: str) -> str:
        """
        متن را از تمام صفحات PDF استخراج می‌کند.

        Args:
            raw_bytes: محتوای باینری PDF
            file_name: نام فایل برای error messages

        Returns:
            متن کامل سند با جداکننده صفحه

        Raises:
            ValueError: اگر PDF خراب باشد یا هیچ متنی نداشته باشد
        """
        try:
            import pypdf  # noqa: import داخل متد برای lazy loading
        except ImportError:
            raise ImportError(
                "pypdf نصب نیست. دستور زیر را اجرا کنید:\n"
                "pip install pypdf"
            )

        try:
            pdf_file = io.BytesIO(raw_bytes)
            reader = pypdf.PdfReader(pdf_file)

            if reader.is_encrypted:
                raise ValueError(
                    f"فایل PDF رمزنگاری‌شده است و قابل پردازش نیست: {file_name}"
                )

            pages_text: list[str] = []
            for page_num, page in enumerate(reader.pages, start=1):
                try:
                    page_text = page.extract_text() or ""
                    if page_text.strip():
                        pages_text.append(page_text)
                except Exception as e:
                    # صفحه ناخوانا را رد می‌کنیم و ادامه می‌دهیم
                    pages_text.append(f"[صفحه {page_num}: خطا در استخراج — {e}]")

            if not pages_text:
                raise ValueError(
                    f"هیچ متنی از PDF استخراج نشد: {file_name}\n"
                    "احتمالاً فایل scan‌شده (تصویری) است."
                )

            # صفحات را با جداکننده مشخص به هم وصل می‌کنیم
            full_text = "\n\n--- صفحه جدید ---\n\n".join(pages_text)
            return full_text

        except (pypdf.errors.PdfReadError, Exception) as e:
            if "ValueError" in type(e).__name__:
                raise
            raise ValueError(
                f"خطا در پردازش PDF '{file_name}': {e}"
            ) from e

    async def stream(self, source: str | bytes) -> AsyncIterator[str]:
        """
        متن PDF را صفحه به صفحه yield می‌کند.

        برای فایل‌های PDF بزرگ این متد بهینه‌تر از load کامل است.

        Args:
            source: مسیر فایل یا bytes

        Yields:
            متن هر صفحه به‌صورت جداگانه
        """
        try:
            import pypdf
        except ImportError:
            raise ImportError("pypdf نصب نیست.")

        raw_bytes, file_name = await self._read_source(source)
        pdf_file = __import__("io").BytesIO(raw_bytes)
        reader = pypdf.PdfReader(pdf_file)

        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                yield page_text

    def extract_pdf_metadata(self, raw_bytes: bytes) -> dict:
        """
        متادیتای PDF (عنوان، نویسنده، تاریخ) را استخراج می‌کند.

        برای غنی‌سازی Document.title و Document.tags استفاده می‌شود.

        Args:
            raw_bytes: محتوای باینری PDF

        Returns:
            دیکشنری متادیتا — کلیدهای موجود متغیر است
        """
        try:
            import pypdf
            reader = pypdf.PdfReader(__import__("io").BytesIO(raw_bytes))
            info = reader.metadata or {}
            return {
                "pdf_title": info.get("/Title", ""),
                "pdf_author": info.get("/Author", ""),
                "pdf_subject": info.get("/Subject", ""),
                "pdf_creator": info.get("/Creator", ""),
                "pdf_page_count": len(reader.pages),
            }
        except Exception:
            return {}
