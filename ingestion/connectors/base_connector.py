"""
Base Connector — پایه‌ی مشترک تمام Connector‌ها

این کلاس:
  - IConnector را پیاده‌سازی می‌کند
  - Utility‌های مشترک (checksum، metadata اولیه، اعتبارسنجی) را فراهم می‌کند
  - Subclass‌ها فقط _extract_text() را override می‌کنند

جریان کار:
  load(source, metadata)
    ├── _validate_source()
    ├── _read_bytes()
    ├── _compute_checksum()
    ├── _build_document()  → Document(status=PENDING)
    └── برگرداندن Document
"""

from __future__ import annotations

import hashlib
import os
from abc import abstractmethod
from typing import AsyncIterator

from core.interfaces.i_connector import IConnector
from core.models.domain import Document, DocumentStatus, SourceType


class BaseConnector(IConnector):
    """
    کلاس پایه برای تمام connector‌های فایلی.

    Subclass‌ها باید پیاده‌سازی کنند:
      - supported_extensions
      - source_type
      - _extract_text(raw_bytes) → str
    """

    MAX_FILE_SIZE_MB: int = 50  # حداکثر اندازه فایل قابل قبول

    # ------------------------------------------------------------------
    # Abstract properties — subclass تعیین می‌کند
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def source_type(self) -> SourceType:
        """نوع سند (PDF، DOCX، TXT و ...) برای ذخیره در Document."""
        ...

    @abstractmethod
    async def _extract_text(self, raw_bytes: bytes, file_name: str) -> str:
        """
        متن خام را از bytes استخراج می‌کند.

        Args:
            raw_bytes: محتوای باینری فایل
            file_name: نام فایل برای context بهتر در error messages

        Returns:
            متن خام استخراج‌شده (بدون پاکسازی — این کار processor است)

        Raises:
            ValueError: اگر فایل قابل پردازش نباشد
        """
        ...

    # ------------------------------------------------------------------
    # IConnector implementation
    # ------------------------------------------------------------------

    async def load(self, source: str | bytes, metadata: dict) -> Document:
        """
        سند را بارگذاری کرده و Document domain object می‌سازد.

        Args:
            source:   مسیر فایل (str) یا محتوای باینری (bytes)
            metadata: باید شامل tenant_id، workspace_id و title باشد

        Returns:
            Document با status=PENDING و checksum محاسبه‌شده

        Raises:
            ValueError: اگر metadata ناقص باشد یا فایل قابل پردازش نباشد
            FileNotFoundError: اگر مسیر فایل وجود نداشته باشد
        """
        self._validate_metadata(metadata)

        raw_bytes, file_name = await self._read_source(source)
        self._validate_file_size(raw_bytes, file_name)

        checksum = self._compute_checksum(raw_bytes)

        document = Document(
            workspace_id=metadata["workspace_id"],
            tenant_id=metadata["tenant_id"],
            title=metadata.get("title") or file_name,
            source_type=self.source_type,
            status=DocumentStatus.PENDING,
            checksum=checksum,
            tags=metadata.get("tags", []),
        )

        return document

    async def stream(self, source: str | bytes) -> AsyncIterator[str]:
        """
        متن سند را به‌صورت streaming برمی‌گرداند.

        در MVP از load کامل استفاده می‌شود — streaming واقعی در Phase 3 scale-out.
        برای فایل‌های بزرگ می‌توان این متد را در subclass override کرد.

        Args:
            source: مسیر فایل یا bytes

        Yields:
            کل متن در یک chunk (MVP)
        """
        raw_bytes, file_name = await self._read_source(source)
        text = await self._extract_text(raw_bytes, file_name)
        yield text

    # ------------------------------------------------------------------
    # Shared utilities
    # ------------------------------------------------------------------

    async def extract_text_from_source(
        self, source: str | bytes
    ) -> tuple[str, str]:
        """
        متن و نام فایل را استخراج می‌کند.

        توسط pipeline برای گرفتن متن پس از ساخت Document استفاده می‌شود.

        Returns:
            (text, file_name)
        """
        raw_bytes, file_name = await self._read_source(source)
        text = await self._extract_text(raw_bytes, file_name)
        return text, file_name

    async def _read_source(self, source: str | bytes) -> tuple[bytes, str]:
        """
        source را به bytes تبدیل می‌کند.

        Args:
            source: مسیر فایل یا bytes مستقیم

        Returns:
            (raw_bytes, file_name)
        """
        if isinstance(source, bytes):
            return source, "uploaded_file"

        if isinstance(source, str):
            if not os.path.exists(source):
                raise FileNotFoundError(f"فایل یافت نشد: {source}")
            file_name = os.path.basename(source)
            with open(source, "rb") as f:
                return f.read(), file_name

        raise TypeError(f"نوع source پشتیبانی نمی‌شود: {type(source)}")

    @staticmethod
    def _compute_checksum(raw_bytes: bytes) -> str:
        """
        SHA-256 hash فایل را محاسبه می‌کند.

        برای تشخیص اسناد تکراری در DocumentRepository استفاده می‌شود.

        Args:
            raw_bytes: محتوای باینری فایل

        Returns:
            "sha256:<hex_digest>"
        """
        digest = hashlib.sha256(raw_bytes).hexdigest()
        return f"sha256:{digest}"

    @staticmethod
    def _validate_metadata(metadata: dict) -> None:
        """
        وجود فیلدهای اجباری metadata را بررسی می‌کند.

        Args:
            metadata: دیکشنری metadata ارسالی از API

        Raises:
            ValueError: اگر tenant_id یا workspace_id موجود نباشد
        """
        required = {"tenant_id", "workspace_id"}
        missing = required - metadata.keys()
        if missing:
            raise ValueError(
                f"فیلدهای اجباری metadata وجود ندارند: {missing}"
            )
        for key in required:
            if not metadata[key]:
                raise ValueError(f"مقدار '{key}' در metadata نمی‌تواند خالی باشد")

    def _validate_file_size(self, raw_bytes: bytes, file_name: str) -> None:
        """
        اندازه فایل را با حداکثر مجاز مقایسه می‌کند.

        Args:
            raw_bytes: محتوای فایل
            file_name: برای error message

        Raises:
            ValueError: اگر فایل از حد مجاز بزرگ‌تر باشد
        """
        size_mb = len(raw_bytes) / (1024 * 1024)
        if size_mb > self.MAX_FILE_SIZE_MB:
            raise ValueError(
                f"فایل '{file_name}' ({size_mb:.1f}MB) از حداکثر "
                f"مجاز ({self.MAX_FILE_SIZE_MB}MB) بزرگ‌تر است"
            )
