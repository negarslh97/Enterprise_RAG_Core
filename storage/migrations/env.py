"""
Alembic Environment Script

این فایل Alembic را به تنظیمات پروژه و ORM models وصل می‌کند.
هر بار که alembic revision یا alembic upgrade صدا زده می‌شود، این اجرا می‌شود.

دو mode:
  - offline: SQL را به فایل می‌نویسد (بدون اتصال به DB)
  - online:  مستقیماً به DB وصل می‌شود و migration اجرا می‌کند
"""

import os
import sys
from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

# اضافه کردن ریشه پروژه به Python path
# تا import های core/ و storage/ کار کنند
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core.config.settings import get_settings
from storage.orm_models import Base  # noqa: F401 — import برای autogenerate

# ---------------------------------------------------------------------------
# Alembic Config
# ---------------------------------------------------------------------------

config = context.config
settings = get_settings()

# Database URL را از Settings می‌خوانیم (نه از alembic.ini)
# از sync URL استفاده می‌کنیم چون Alembic synchronous است
config.set_main_option("sqlalchemy.url", settings.db.sync_url)

# تنظیم logging از alembic.ini
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Metadata برای autogenerate (تشخیص خودکار تغییرات)
target_metadata = Base.metadata


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def include_object(object, name, type_, reflected, compare_to):
    """
    تعیین می‌کند کدام objects در autogenerate لحاظ شوند.

    جداول سیستمی PostgreSQL و pgvector را رد می‌کنیم.
    """
    if type_ == "table" and name in ("spatial_ref_sys",):
        return False
    return True


# ---------------------------------------------------------------------------
# Offline mode
# ---------------------------------------------------------------------------


def run_migrations_offline() -> None:
    """
    Migration را بدون اتصال واقعی به DB اجرا می‌کند.
    خروجی: SQL script برای بررسی یا اجرای دستی.
    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_object=include_object,
        compare_type=True,          # تشخیص تغییر نوع ستون
        compare_server_default=True,  # تشخیص تغییر مقدار پیش‌فرض
    )

    with context.begin_transaction():
        context.run_migrations()


# ---------------------------------------------------------------------------
# Online mode
# ---------------------------------------------------------------------------


def run_migrations_online() -> None:
    """
    Migration را با اتصال واقعی به DB اجرا می‌کند.
    از NullPool استفاده می‌کنیم تا migration connection با app pool تداخل نداشته باشد.
    """
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            include_object=include_object,
            compare_type=True,
            compare_server_default=True,
        )

        with context.begin_transaction():
            context.run_migrations()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
