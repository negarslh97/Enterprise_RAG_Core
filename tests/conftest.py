"""
pytest Configuration & Shared Fixtures

تنظیمات اجرای تست برای کل پروژه.
"""

import asyncio
import sys
import os

import pytest

# اضافه کردن ریشه پروژه به Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# asyncio mode
# ---------------------------------------------------------------------------


def pytest_configure(config):
    """ثبت marker های اختصاصی."""
    config.addinivalue_line(
        "markers",
        "integration: نیاز به دیتابیس واقعی دارد — با --integration اجرا شود",
    )


def pytest_collection_modifyitems(config, items):
    """تست‌های integration را بدون --integration رد می‌کند."""
    if not config.getoption("--integration", default=False):
        skip_integration = pytest.mark.skip(reason="از --integration برای اجرا استفاده کنید")
        for item in items:
            if "integration" in item.keywords:
                item.add_marker(skip_integration)


def pytest_addoption(parser):
    parser.addoption(
        "--integration",
        action="store_true",
        default=False,
        help="تست‌های integration (نیاز به دیتابیس) را نیز اجرا کن",
    )
