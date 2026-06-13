"""
Chunk Repository — مدیریت chunk‌های متنی

این Repository مسئول:
  - ذخیره دسته‌ای chunk‌ها پس از chunking pipeline
  - خواندن chunk‌ها برای retrieval و context assembly
  - حذف chunk‌ها هنگام re-indexing سند
"""

from __future__ import annotations

from typing import Optional, Sequence

from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession

from core.models.domain import Chunk
from storage.orm_models import ChunkORM
from storage.repositories.base_repository import BaseRepository


class ChunkRepository(BaseRepository[ChunkORM, Chunk]):
    """Repository اختصاصی برای مدیریت Chunk‌ها."""

    orm_class = ChunkORM

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    # ------------------------------------------------------------------
    # Create
    # ------------------------------------------------------------------

    async def create(self, chunk: Chunk) -> Chunk:
        """
        یک chunk را ذخیره می‌کند.

        Args:
            chunk: Chunk domain object

        Returns:
            Chunk با id پر‌شده
        """
        orm_obj = ChunkORM.from_domain(chunk)
        saved = await self.add(orm_obj)
        return saved.to_domain()

    async def bulk_create(self, chunks: list[Chunk]) -> list[Chunk]:
        """
        ذخیره دسته‌ای chunk‌ها در یک تراکنش.

        بسیار مهم برای بهینگی — به‌جای N round-trip، یک flush انجام می‌دهد.

        Args:
            chunks: لیست Chunk objects

        Returns:
            لیست Chunk objects ذخیره‌شده
        """
        orm_objects = [ChunkORM.from_domain(c) for c in chunks]
        for orm_obj in orm_objects:
            self._session.add(orm_obj)

        await self._session.flush()

        # refresh برای دریافت مقادیر default از دیتابیس
        for orm_obj in orm_objects:
            await self._session.refresh(orm_obj)

        return [obj.to_domain() for obj in orm_objects]

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    async def get_by_id(self, chunk_id: str, tenant_id: str) -> Optional[Chunk]:
        """
        یک chunk را با ایزولاسیون tenant می‌خواند.

        Args:
            chunk_id:  شناسه chunk
            tenant_id: ایزولاسیون tenant

        Returns:
            Chunk یا None
        """
        result = await self._session.execute(
            select(ChunkORM).where(
                ChunkORM.id == chunk_id,
                ChunkORM.tenant_id == tenant_id,
            )
        )
        orm_obj = result.scalar_one_or_none()
        return orm_obj.to_domain() if orm_obj else None

    async def get_by_document(
        self,
        document_id: str,
        tenant_id: str,
    ) -> Sequence[Chunk]:
        """
        تمام chunk‌های یک سند را به‌ترتیب chunk_index برمی‌گرداند.

        Args:
            document_id: شناسه سند
            tenant_id:   ایزولاسیون tenant

        Returns:
            لیست Chunk objects مرتب‌شده
        """
        result = await self._session.execute(
            select(ChunkORM)
            .where(
                ChunkORM.document_id == document_id,
                ChunkORM.tenant_id == tenant_id,
            )
            .order_by(ChunkORM.chunk_index.asc())
        )
        return [row.to_domain() for row in result.scalars().all()]

    async def get_many_by_ids(
        self, chunk_ids: list[str], tenant_id: str
    ) -> list[Chunk]:
        """
        بارگذاری چند chunk همزمان — برای context assembly.

        ترتیب نتایج با ترتیب chunk_ids حفظ می‌شود.

        Args:
            chunk_ids: لیست شناسه‌های مورد نیاز
            tenant_id: ایزولاسیون tenant

        Returns:
            لیست Chunk objects به همان ترتیب
        """
        if not chunk_ids:
            return []

        result = await self._session.execute(
            select(ChunkORM).where(
                ChunkORM.id.in_(chunk_ids),
                ChunkORM.tenant_id == tenant_id,
            )
        )
        chunks_map = {row.id: row.to_domain() for row in result.scalars().all()}
        return [chunks_map[cid] for cid in chunk_ids if cid in chunks_map]

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    async def delete_by_document(
        self, document_id: str, tenant_id: str
    ) -> int:
        """
        حذف تمام chunk‌های یک سند — برای re-indexing.

        Embedding‌های مرتبط از طریق CASCADE حذف می‌شوند.

        Args:
            document_id: شناسه سند
            tenant_id:   ایزولاسیون tenant

        Returns:
            تعداد chunk‌های حذف‌شده
        """
        result = await self._session.execute(
            delete(ChunkORM)
            .where(
                ChunkORM.document_id == document_id,
                ChunkORM.tenant_id == tenant_id,
            )
            .returning(ChunkORM.id)
        )
        return len(result.scalars().all())
