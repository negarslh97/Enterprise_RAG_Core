"""
Document Repository — مدیریت اسناد و متادیتا

این Repository مسئول تمام عملیات CRUD روی جدول documents است.

نکات امنیتی:
  - تمام query‌ها tenant_id را به‌صورت اجباری فیلتر می‌کنند (TSD Section 7).
  - checksum برای تشخیص اسناد تکراری استفاده می‌شود.
  - تغییر status از طریق متد اختصاصی update_status انجام می‌شود (نه update_fields مستقیم).
"""

from __future__ import annotations

from typing import Optional, Sequence

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from core.models.domain import Document, DocumentStatus
from storage.orm_models import DocumentORM
from storage.repositories.base_repository import BaseRepository


class DocumentRepository(BaseRepository[DocumentORM, Document]):
    """
    Repository اختصاصی برای مدیریت Document‌ها.

    همه متدها tenant_id را به‌عنوان پارامتر اجباری می‌گیرند
    تا ایزولاسیون داده بین tenant‌ها تضمین شود.
    """

    orm_class = DocumentORM

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    # ------------------------------------------------------------------
    # Create
    # ------------------------------------------------------------------

    async def create(self, document: Document) -> Document:
        """
        یک سند جدید را در دیتابیس ذخیره می‌کند.

        Args:
            document: Domain Model آماده برای ذخیره

        Returns:
            Document با اطمینان از ذخیره‌شدن (همان ورودی پس از flush)
        """
        orm_obj = DocumentORM.from_domain(document)
        saved = await self.add(orm_obj)
        return saved.to_domain()

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    async def get_by_id(
        self, document_id: str, tenant_id: str
    ) -> Optional[Document]:
        """
        سند را بر اساس ID و tenant_id می‌خواند.

        Args:
            document_id: شناسه سند
            tenant_id:   شناسه tenant — برای ایزولاسیون اجباری است

        Returns:
            Document یا None اگر یافت نشد یا به tenant تعلق نداشت
        """
        result = await self._session.execute(
            select(DocumentORM).where(
                DocumentORM.id == document_id,
                DocumentORM.tenant_id == tenant_id,
            )
        )
        orm_obj = result.scalar_one_or_none()
        return orm_obj.to_domain() if orm_obj else None

    async def list_by_workspace(
        self,
        workspace_id: str,
        tenant_id: str,
        status: Optional[DocumentStatus] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Sequence[Document]:
        """
        فهرست اسناد یک workspace با فیلتر اختیاری بر اساس status.

        Args:
            workspace_id: شناسه workspace
            tenant_id:    شناسه tenant (اجباری)
            status:       فیلتر وضعیت — اگر None باشد همه وضعیت‌ها برمی‌گردد
            limit:        حداکثر تعداد نتایج
            offset:       برای pagination

        Returns:
            لیست Document objects
        """
        stmt = select(DocumentORM).where(
            DocumentORM.workspace_id == workspace_id,
            DocumentORM.tenant_id == tenant_id,
        )
        if status is not None:
            stmt = stmt.where(DocumentORM.status == status.value)

        stmt = stmt.order_by(DocumentORM.created_at.desc()).limit(limit).offset(offset)
        result = await self._session.execute(stmt)
        return [row.to_domain() for row in result.scalars().all()]

    async def find_by_checksum(
        self, checksum: str, workspace_id: str, tenant_id: str
    ) -> Optional[Document]:
        """
        جستجو بر اساس checksum برای تشخیص اسناد تکراری.

        Args:
            checksum:     هش MD5/SHA256 محتوای فایل
            workspace_id: محدوده جستجو
            tenant_id:    ایزولاسیون tenant

        Returns:
            سند موجود یا None
        """
        result = await self._session.execute(
            select(DocumentORM).where(
                DocumentORM.checksum == checksum,
                DocumentORM.workspace_id == workspace_id,
                DocumentORM.tenant_id == tenant_id,
            )
        )
        orm_obj = result.scalar_one_or_none()
        return orm_obj.to_domain() if orm_obj else None

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    async def update_status(
        self,
        document_id: str,
        tenant_id: str,
        status: DocumentStatus,
    ) -> bool:
        """
        تغییر وضعیت سند — تنها راه مجاز برای update وضعیت.

        Args:
            document_id: شناسه سند
            tenant_id:   ایزولاسیون tenant
            status:      وضعیت جدید

        Returns:
            True اگر به‌روزرسانی موفق باشد
        """
        result = await self._session.execute(
            update(DocumentORM)
            .where(
                DocumentORM.id == document_id,
                DocumentORM.tenant_id == tenant_id,
            )
            .values(status=status.value)
            .returning(DocumentORM.id)
        )
        return result.scalar_one_or_none() is not None

    async def update_checksum(
        self, document_id: str, tenant_id: str, checksum: str
    ) -> bool:
        """
        ذخیره checksum پس از محاسبه در ingestion pipeline.

        Args:
            document_id: شناسه سند
            tenant_id:   ایزولاسیون tenant
            checksum:    هش محاسبه‌شده

        Returns:
            True اگر به‌روزرسانی موفق باشد
        """
        result = await self._session.execute(
            update(DocumentORM)
            .where(
                DocumentORM.id == document_id,
                DocumentORM.tenant_id == tenant_id,
            )
            .values(checksum=checksum)
            .returning(DocumentORM.id)
        )
        return result.scalar_one_or_none() is not None

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    async def delete(self, document_id: str, tenant_id: str) -> bool:
        """
        حذف سند و تمام chunk‌ها و embedding‌های مرتبط (CASCADE).

        Args:
            document_id: شناسه سند
            tenant_id:   ایزولاسیون tenant

        Returns:
            True اگر سند یافته و حذف شده باشد
        """
        # ابتدا وجود سند را با tenant check می‌کنیم
        orm_obj = await self._session.get(DocumentORM, document_id)
        if not orm_obj or orm_obj.tenant_id != tenant_id:
            return False
        await self._session.delete(orm_obj)
        return True
