"""
Connector Registry — مسیریابی فایل‌ها به Connector مناسب

این ماژول یک registry ساده برای ثبت و جستجوی connector‌ها است.
Pipeline به‌جای مستقیم import کردن connector‌ها، از این registry استفاده می‌کند.

اصل Decoupling:
  pipeline.py نمی‌داند PDFConnector وجود دارد — فقط از registry می‌پرسد.
  اضافه کردن connector جدید فقط یک خط ثبت در registry است.
"""

from __future__ import annotations

import os

from core.interfaces.i_connector import IConnector
from ingestion.connectors.base_connector import BaseConnector
from ingestion.connectors.docx_connector import DOCXConnector
from ingestion.connectors.pdf_connector import PDFConnector
from ingestion.connectors.txt_connector import APIConnector, HTMLConnector, TXTConnector


class ConnectorRegistry:
    """
    Registry مرکزی connector‌ها.

    Connector‌ها بر اساس پسوند فایل ثبت می‌شوند.
    Pipeline از get_connector() برای دریافت connector مناسب استفاده می‌کند.
    """

    def __init__(self) -> None:
        # mapping: پسوند فایل → instance connector
        self._registry: dict[str, BaseConnector] = {}

        # ثبت connector‌های پیش‌فرض
        self._register_defaults()

    def _register_defaults(self) -> None:
        """Connector‌های built-in را ثبت می‌کند."""
        self.register(PDFConnector())
        self.register(DOCXConnector())
        self.register(TXTConnector())
        self.register(HTMLConnector())
        self.register(APIConnector())

    def register(self, connector: BaseConnector) -> None:
        """
        یک connector را برای پسوندهای پشتیبانی‌شده‌اش ثبت می‌کند.

        Args:
            connector: instance connector که باید ثبت شود

        Note:
            اگر پسوند از قبل ثبت شده باشد، connector جدید جایگزین می‌شود.
            این رفتار برای domain extensions مفید است
            (مثلاً MedicalPDFConnector جایگزین PDFConnector می‌شود).
        """
        for ext in connector.supported_extensions:
            self._registry[ext.lower()] = connector

    def get_connector(self, file_name_or_ext: str) -> IConnector:
        """
        Connector مناسب برای فایل داده‌شده را برمی‌گرداند.

        Args:
            file_name_or_ext: نام فایل (مثل "report.pdf") یا پسوند (مثل ".pdf")

        Returns:
            Connector مناسب

        Raises:
            ValueError: اگر پسوند پشتیبانی نمی‌شود
        """
        # پسوند را استخراج می‌کنیم
        if "." in file_name_or_ext and not file_name_or_ext.startswith("."):
            _, ext = os.path.splitext(file_name_or_ext)
        else:
            ext = file_name_or_ext

        ext = ext.lower()
        connector = self._registry.get(ext)

        if connector is None:
            supported = sorted(self._registry.keys())
            raise ValueError(
                f"پسوند '{ext}' پشتیبانی نمی‌شود.\n"
                f"پسوندهای پشتیبانی‌شده: {supported}"
            )

        return connector

    def get_api_connector(self) -> IConnector:
        """APIConnector را برای متن خام برمی‌گرداند."""
        return APIConnector()

    def supported_extensions(self) -> list[str]:
        """فهرست تمام پسوندهای پشتیبانی‌شده را برمی‌گرداند."""
        return sorted(self._registry.keys())


# Singleton registry — در سراسر برنامه استفاده می‌شود
_registry: ConnectorRegistry | None = None


def get_connector_registry() -> ConnectorRegistry:
    """Singleton registry را برمی‌گرداند."""
    global _registry
    if _registry is None:
        _registry = ConnectorRegistry()
    return _registry
