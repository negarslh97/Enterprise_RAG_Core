"""
DOCX Connector — استخراج متن از فایل‌های Word

از کتابخانه python-docx استفاده می‌کند.

ساختار استخراج:
  - پاراگراف‌ها به‌ترتیب
  - جداول: هر سلول به‌صورت یک خط
  - Heading‌ها با نشانه‌گذاری (#) حفظ می‌شوند
  - header/footer نادیده گرفته می‌شوند (معمولاً نویز هستند)
"""

from __future__ import annotations

import io
from typing import AsyncIterator

from core.models.domain import SourceType
from ingestion.connectors.base_connector import BaseConnector


class DOCXConnector(BaseConnector):
    """
    Connector برای فایل‌های Microsoft Word (.docx).

    ساختار سند (heading‌ها، پاراگراف‌ها، جداول) را
    به متن خطی با حفظ سلسله‌مراتب تبدیل می‌کند.
    """

    @property
    def supported_extensions(self) -> list[str]:
        return [".docx", ".doc"]

    @property
    def source_type(self) -> SourceType:
        return SourceType.DOCX

    async def _extract_text(self, raw_bytes: bytes, file_name: str) -> str:
        """
        متن را از ساختار DOCX استخراج می‌کند.

        Args:
            raw_bytes: محتوای باینری DOCX
            file_name: نام فایل برای error messages

        Returns:
            متن کامل با ساختار markdown-like

        Raises:
            ValueError: اگر فایل قابل پردازش نباشد
        """
        try:
            from docx import Document as DocxDocument  # noqa
        except ImportError:
            raise ImportError(
                "python-docx نصب نیست. دستور زیر را اجرا کنید:\n"
                "pip install python-docx"
            )

        try:
            docx_file = io.BytesIO(raw_bytes)
            doc = DocxDocument(docx_file)

            sections: list[str] = []

            # استخراج پاراگراف‌ها با حفظ heading hierarchy
            for para in doc.paragraphs:
                text = para.text.strip()
                if not text:
                    continue

                style_name = para.style.name.lower() if para.style else ""

                if "heading 1" in style_name:
                    sections.append(f"# {text}")
                elif "heading 2" in style_name:
                    sections.append(f"## {text}")
                elif "heading 3" in style_name:
                    sections.append(f"### {text}")
                elif "heading" in style_name:
                    sections.append(f"#### {text}")
                else:
                    sections.append(text)

            # استخراج جداول
            for table_idx, table in enumerate(doc.tables, start=1):
                table_rows: list[str] = []
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    # سلول‌های تکراری (merge) را حذف می‌کنیم
                    unique_cells = list(dict.fromkeys(cells))
                    non_empty = [c for c in unique_cells if c]
                    if non_empty:
                        table_rows.append(" | ".join(non_empty))

                if table_rows:
                    sections.append(f"\n[جدول {table_idx}]\n" + "\n".join(table_rows))

            if not sections:
                raise ValueError(
                    f"هیچ متنی از DOCX استخراج نشد: {file_name}"
                )

            return "\n\n".join(sections)

        except Exception as e:
            if "ValueError" in type(e).__name__:
                raise
            raise ValueError(
                f"خطا در پردازش DOCX '{file_name}': {e}"
            ) from e

    async def stream(self, source: str | bytes) -> AsyncIterator[str]:
        """
        متن DOCX را بخش به بخش yield می‌کند.

        هر heading و بلوک پاراگراف‌های مرتبط به‌صورت جداگانه yield می‌شود.

        Args:
            source: مسیر فایل یا bytes

        Yields:
            متن هر section
        """
        try:
            from docx import Document as DocxDocument
        except ImportError:
            raise ImportError("python-docx نصب نیست.")

        raw_bytes, file_name = await self._read_source(source)
        docx_file = io.BytesIO(raw_bytes)
        doc = DocxDocument(docx_file)

        current_section: list[str] = []

        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue

            style_name = para.style.name.lower() if para.style else ""
            is_heading = "heading" in style_name

            if is_heading and current_section:
                yield "\n".join(current_section)
                current_section = [text]
            else:
                current_section.append(text)

        if current_section:
            yield "\n".join(current_section)
