"""
TXT Connector — استخراج متن از فایل‌های متنی ساده

ساده‌ترین connector — فقط encoding را مدیریت می‌کند.
از UTF-8 به‌عنوان encoding اصلی استفاده می‌شود
و در صورت شکست به latin-1 fallback می‌کند.
"""

from __future__ import annotations

from typing import AsyncIterator

from core.models.domain import SourceType
from ingestion.connectors.base_connector import BaseConnector


class TXTConnector(BaseConnector):
    """
    Connector برای فایل‌های متنی ساده (.txt).

    encoding‌های پشتیبانی‌شده (به ترتیب اولویت):
      utf-8, utf-8-sig (BOM), cp1256 (فارسی/عربی), latin-1
    """

    ENCODINGS_TO_TRY = ["utf-8", "utf-8-sig", "cp1256", "latin-1"]

    @property
    def supported_extensions(self) -> list[str]:
        return [".txt", ".text", ".md", ".rst"]

    @property
    def source_type(self) -> SourceType:
        return SourceType.TXT

    async def _extract_text(self, raw_bytes: bytes, file_name: str) -> str:
        """
        متن را با تشخیص خودکار encoding استخراج می‌کند.

        Args:
            raw_bytes: محتوای فایل
            file_name: نام فایل

        Returns:
            متن decode‌شده

        Raises:
            ValueError: اگر با هیچ encoding قابل decode نباشد
        """
        for encoding in self.ENCODINGS_TO_TRY:
            try:
                return raw_bytes.decode(encoding)
            except (UnicodeDecodeError, LookupError):
                continue

        raise ValueError(
            f"نمی‌توان فایل '{file_name}' را decode کرد. "
            f"encoding‌های امتحان‌شده: {self.ENCODINGS_TO_TRY}"
        )

    async def stream(self, source: str | bytes) -> AsyncIterator[str]:
        """
        متن را در چند chunk yield می‌کند — بهینه برای فایل‌های بزرگ.

        هر chunk یک بخش 4096 کاراکتری است.
        """
        raw_bytes, file_name = await self._read_source(source)
        text = await self._extract_text(raw_bytes, file_name)

        chunk_size = 4096
        for i in range(0, len(text), chunk_size):
            yield text[i:i + chunk_size]


# ---------------------------------------------------------------------------
# HTML Connector
# ---------------------------------------------------------------------------


class HTMLConnector(BaseConnector):
    """
    Connector برای فایل‌های HTML.

    از BeautifulSoup برای پارس و حذف tag‌ها استفاده می‌کند.
    script و style tag‌ها حذف می‌شوند.
    ساختار (heading‌ها، پاراگراف‌ها) با جداکننده خط حفظ می‌شود.
    """

    @property
    def supported_extensions(self) -> list[str]:
        return [".html", ".htm", ".xhtml"]

    @property
    def source_type(self) -> SourceType:
        return SourceType.HTML

    async def _extract_text(self, raw_bytes: bytes, file_name: str) -> str:
        """
        متن را از HTML با حذف tag‌ها استخراج می‌کند.

        Args:
            raw_bytes: محتوای HTML
            file_name: نام فایل

        Returns:
            متن پاکسازی‌شده

        Raises:
            ImportError: اگر beautifulsoup4 نصب نباشد
        """
        try:
            from bs4 import BeautifulSoup  # noqa
        except ImportError:
            raise ImportError(
                "beautifulsoup4 نصب نیست. دستور زیر را اجرا کنید:\n"
                "pip install beautifulsoup4"
            )

        try:
            # encoding را از HTML meta tag تشخیص می‌دهیم یا utf-8 استفاده می‌کنیم
            html_text = raw_bytes.decode("utf-8", errors="replace")
            soup = BeautifulSoup(html_text, "html.parser")

            # حذف عناصر غیرمحتوایی
            for tag in soup(["script", "style", "nav", "footer", "head"]):
                tag.decompose()

            # استخراج متن با جداکننده خط
            lines: list[str] = []
            for element in soup.find_all(
                ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "td", "th", "div"]
            ):
                text = element.get_text(separator=" ", strip=True)
                if text:
                    tag_name = element.name
                    if tag_name == "h1":
                        lines.append(f"# {text}")
                    elif tag_name == "h2":
                        lines.append(f"## {text}")
                    elif tag_name in ("h3", "h4", "h5", "h6"):
                        lines.append(f"### {text}")
                    else:
                        lines.append(text)

            if not lines:
                # fallback: get_text ساده
                text = soup.get_text(separator="\n", strip=True)
                if not text:
                    raise ValueError(f"هیچ متنی از HTML استخراج نشد: {file_name}")
                return text

            return "\n\n".join(lines)

        except Exception as e:
            if "ValueError" in type(e).__name__ or "ImportError" in type(e).__name__:
                raise
            raise ValueError(f"خطا در پردازش HTML '{file_name}': {e}") from e

    async def stream(self, source: str | bytes) -> AsyncIterator[str]:
        raw_bytes, file_name = await self._read_source(source)
        text = await self._extract_text(raw_bytes, file_name)
        yield text


# ---------------------------------------------------------------------------
# API Connector — برای متن خام ارسال‌شده از API
# ---------------------------------------------------------------------------


class APIConnector(BaseConnector):
    """
    Connector برای متن خام ارسالی از طریق API.

    وقتی کاربر مستقیماً متن را (نه فایل) به API ارسال می‌کند،
    این connector استفاده می‌شود.
    """

    @property
    def supported_extensions(self) -> list[str]:
        return []  # extension ندارد — از طریق نوع ورودی شناخته می‌شود

    @property
    def source_type(self) -> SourceType:
        return SourceType.API

    async def _extract_text(self, raw_bytes: bytes, file_name: str) -> str:
        """
        متن خام را به‌عنوان UTF-8 decode می‌کند.

        Args:
            raw_bytes: متن به‌صورت bytes
            file_name: (نادیده گرفته می‌شود)

        Returns:
            متن decode‌شده
        """
        try:
            return raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return raw_bytes.decode("utf-8", errors="replace")

    async def stream(self, source: str | bytes) -> AsyncIterator[str]:
        if isinstance(source, str):
            yield source
        else:
            yield source.decode("utf-8", errors="replace")
