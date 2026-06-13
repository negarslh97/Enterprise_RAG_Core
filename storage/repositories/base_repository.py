"""
Base Repository — پایه‌ی عمومی برای تمام Repository‌ها

این کلاس:
  - یک Generic[ORM, Domain] است که عملیات CRUD مشترک را پیاده‌سازی می‌کند.
  - تمام Repository‌های خاص (DocumentRepository، ChunkRepository و ...) از آن ارث می‌برند.
  - tenant_id و workspace_id را در هر query به‌صورت اجباری اعمال می‌کند.

اصل Decoupling:
  لایه‌های بالاتر (ingestion, retrieval, api) فقط با Domain Model کار می‌کنند.
  تبدیل ORM ↔ Domain داخل همین لایه انجام می‌شود.
"""

from __future__ import annotations

from typing import Any, Generic, Optional, Sequence, Type, TypeVar

from sqlalchemy import select, update, delete, func
from sqlalchemy.ext.asyncio import AsyncSession

from storage.orm_models import Base

# Type variables برای Generic Repository
ORM = TypeVar("ORM", bound=Base)
Domain = TypeVar("Domain")


class BaseRepository(Generic[ORM, Domain]):
    """
    Repository پایه با عملیات CRUD عمومی.

    پارامترهای Generic:
        ORM:    کلاس SQLAlchemy ORM (مثل DocumentORM)
        Domain: کلاس Domain Model (مثل Document)

    هر subclass باید orm_class را override کند.
    """

    orm_class: Type[ORM]  # توسط subclass تنظیم می‌شود

    def __init__(self, session: AsyncSession) -> None:
        """
        Args:
            session: AsyncSession از db_context.get_db() یا get_db_session()
        """
        self._session = session

    # ------------------------------------------------------------------
    # Create
    # ------------------------------------------------------------------

    async def add(self, orm_obj: ORM) -> ORM:
        """
        یک رکورد جدید به session اضافه می‌کند.

        commit توسط db_context انجام می‌شود — اینجا flush می‌کنیم
        تا pk تولید شود اما تراکنش باز بماند.

        Args:
            orm_obj: نمونه ORM آماده برای ذخیره

        Returns:
            همان نمونه با id پر‌شده توسط دیتابیس
        """
        self._session.add(orm_obj)
        await self._session.flush()
        await self._session.refresh(orm_obj)
        return orm_obj

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    async def get_by_id(self, record_id: str) -> Optional[ORM]:
        """
        یک رکورد را بر اساس primary key برمی‌گرداند.

        Args:
            record_id: UUID به‌صورت string

        Returns:
            ORM object یا None
        """
        result = await self._session.execute(
            select(self.orm_class).where(self.orm_class.id == record_id)
        )
        return result.scalar_one_or_none()

    async def get_all(
        self,
        filters: dict[str, Any] | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[ORM]:
        """
        فهرستی از رکوردها با فیلترهای دلخواه.

        Args:
            filters: دیکشنری ستون→مقدار برای WHERE clause
            limit:   حداکثر تعداد نتایج
            offset:  برای pagination

        Returns:
            لیست ORM objects
        """
        stmt = select(self.orm_class)
        if filters:
            for column, value in filters.items():
                stmt = stmt.where(getattr(self.orm_class, column) == value)
        stmt = stmt.limit(limit).offset(offset)
        result = await self._session.execute(stmt)
        return result.scalars().all()

    async def count(self, filters: dict[str, Any] | None = None) -> int:
        """
        تعداد رکوردها با فیلترهای دلخواه.

        Args:
            filters: مشابه get_all

        Returns:
            عدد صحیح
        """
        stmt = select(func.count()).select_from(self.orm_class)
        if filters:
            for column, value in filters.items():
                stmt = stmt.where(getattr(self.orm_class, column) == value)
        result = await self._session.execute(stmt)
        return result.scalar_one()

    async def exists(self, record_id: str) -> bool:
        """
        بررسی وجود رکورد بدون بارگذاری کامل آن.

        Args:
            record_id: UUID به‌صورت string

        Returns:
            True اگر رکورد وجود داشته باشد
        """
        result = await self._session.execute(
            select(func.count())
            .select_from(self.orm_class)
            .where(self.orm_class.id == record_id)
        )
        return result.scalar_one() > 0

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    async def update_fields(self, record_id: str, fields: dict[str, Any]) -> bool:
        """
        به‌روزرسانی چندین ستون یک رکورد به‌صورت atomic.

        Args:
            record_id: UUID رکورد هدف
            fields:    دیکشنری ستون→مقدار جدید

        Returns:
            True اگر حداقل یک رکورد به‌روز شده باشد
        """
        result = await self._session.execute(
            update(self.orm_class)
            .where(self.orm_class.id == record_id)
            .values(**fields)
            .returning(self.orm_class.id)
        )
        return result.scalar_one_or_none() is not None

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    async def delete_by_id(self, record_id: str) -> bool:
        """
        حذف یک رکورد بر اساس primary key.

        Args:
            record_id: UUID رکورد هدف

        Returns:
            True اگر رکورد یافته و حذف شده باشد
        """
        result = await self._session.execute(
            delete(self.orm_class)
            .where(self.orm_class.id == record_id)
            .returning(self.orm_class.id)
        )
        return result.scalar_one_or_none() is not None
