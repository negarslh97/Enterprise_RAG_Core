"""
Database Context — مدیریت کانکشن و Session

این ماژول:
  ۱. Engine و SessionFactory async را با تنظیمات settings ساخته و کش می‌کند.
  ۲. یک async context manager برای Session ارائه می‌دهد که در Repository‌ها استفاده می‌شود.
  ۳. یک dependency function برای FastAPI (Depends) فراهم می‌کند.
  ۴. تابع init_db() برای ایجاد extension‌های pgvector را expose می‌کند.

اصل طراحی:
  هیچ لایه‌ای خارج از storage/ نباید مستقیماً با SQLAlchemy کار کند.
  تمام تعاملات از طریق Repository Pattern انجام می‌شود.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from core.config.settings import Settings, get_settings


# ---------------------------------------------------------------------------
# Singleton Engine & SessionFactory
# ---------------------------------------------------------------------------


_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def _get_engine(settings: Settings) -> AsyncEngine:
    """
    ایجاد یا بازگرداندن Async Engine کش‌شده.

    Connection pool روی تنظیمات settings تنظیم می‌شود.
    echo=True فقط در محیط DEV فعال است تا SQL‌های اجراشده لاگ شوند.
    """
    global _engine
    if _engine is None:
        _engine = create_async_engine(
            settings.db.url,
            pool_size=settings.db.pool_size,
            max_overflow=settings.db.max_overflow,
            echo=settings.debug,                  # لاگ SQL فقط در DEV
            pool_pre_ping=True,                   # بررسی سلامت کانکشن قبل از استفاده
            pool_recycle=3600,                    # بازسازی کانکشن‌های قدیمی هر ساعت
        )
    return _engine


def _get_session_factory(settings: Settings) -> async_sessionmaker[AsyncSession]:
    """
    ایجاد یا بازگرداندن SessionFactory کش‌شده.

    expire_on_commit=False: پس از commit، attribute‌ها از حافظه حذف نمی‌شوند
    تا بتوان بلافاصله از ORM object استفاده کرد (مفید در async).
    """
    global _session_factory
    if _session_factory is None:
        engine = _get_engine(settings)
        _session_factory = async_sessionmaker(
            bind=engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autocommit=False,
            autoflush=False,
        )
    return _session_factory


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@asynccontextmanager
async def get_db_session(
    settings: Settings | None = None,
) -> AsyncGenerator[AsyncSession, None]:
    """
    Async context manager برای مدیریت چرخه حیات Session.

    استفاده در Repository‌ها و کدهای غیر-FastAPI:

        async with get_db_session() as session:
            result = await session.execute(...)

    در صورت بروز exception، rollback اتوماتیک انجام می‌شود.
    Session در هر صورت (موفق یا ناموفق) بسته می‌شود.
    """
    if settings is None:
        settings = get_settings()

    factory = _get_session_factory(settings)
    session: AsyncSession = factory()

    try:
        yield session
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()


async def get_db(settings: Settings | None = None) -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI Dependency — تزریق Session به endpoint‌ها.

    استفاده در endpoint:

        @router.get("/items")
        async def list_items(db: AsyncSession = Depends(get_db)):
            ...

    برخلاف get_db_session، این تابع یک generator است نه context manager
    تا با FastAPI Dependency Injection سازگار باشد.
    """
    if settings is None:
        settings = get_settings()

    factory = _get_session_factory(settings)
    session: AsyncSession = factory()

    try:
        yield session
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()


async def init_db(settings: Settings | None = None) -> None:
    """
    راه‌اندازی اولیه دیتابیس.

    این تابع هنگام startup اپلیکیشن صدا زده می‌شود:
      ۱. Extension  pgvector را فعال می‌کند.
      ۲. جداول را در صورت عدم وجود می‌سازد (فقط برای DEV/TEST).
         در Production از Alembic migrations استفاده شود.

    Args:
        settings: در صورت None از get_settings() استفاده می‌شود.
    """
    if settings is None:
        settings = get_settings()

    engine = _get_engine(settings)

    async with engine.begin() as conn:
        # فعال‌سازی pgvector extension
        await conn.execute(
            __import__("sqlalchemy").text("CREATE EXTENSION IF NOT EXISTS vector")
        )

        # ساخت جداول فقط در محیط‌های غیر production
        if not settings.is_production:
            from storage.orm_models import Base
            await conn.run_sync(Base.metadata.create_all)


async def dispose_db() -> None:
    """
    بستن تمام کانکشن‌های pool هنگام shutdown اپلیکیشن.

    در lifespan handler فراخوانی می‌شود.
    """
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None
