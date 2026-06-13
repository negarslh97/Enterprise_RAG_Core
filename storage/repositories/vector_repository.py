"""
Vector Repository — ذخیره‌سازی و جستجوی بردارهای متنی

این Repository مسئول:
  ۱. ذخیره (upsert) embedding‌ها در جدول embeddings با pgvector
  ۲. جستجوی تقریبی نزدیک‌ترین همسایه (ANN) با cosine similarity
  ۳. فیلترینگ الزامی بر اساس tenant_id و workspace_id

پیاده‌سازی IVectorDB:
  این کلاس interface تعریف‌شده در core/interfaces/i_vector_db.py را پیاده‌سازی می‌کند.
  جایگزینی با Qdrant یا Weaviate در آینده نیازمند تنها پیاده‌سازی همین interface است.

pgvector operators:
  <=>  cosine distance  (ما از این استفاده می‌کنیم — مناسب text embedding)
  <->  L2 / euclidean distance
  <#>  negative inner product
"""

from __future__ import annotations

from typing import Optional, Sequence

from sqlalchemy import select, delete, text
from sqlalchemy.ext.asyncio import AsyncSession

from core.interfaces.i_vector_db import IVectorDB, VectorSearchResult
from core.models.domain import Chunk, Embedding
from storage.orm_models import ChunkORM, EmbeddingORM
from storage.repositories.base_repository import BaseRepository


class VectorRepository(BaseRepository[EmbeddingORM, Embedding], IVectorDB):
    """
    پیاده‌سازی pgvector برای ذخیره و جستجوی بردارهای متنی.

    از هر دو BaseRepository (CRUD) و IVectorDB (contract) ارث می‌برد.
    """

    orm_class = EmbeddingORM

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    # ------------------------------------------------------------------
    # IVectorDB — upsert
    # ------------------------------------------------------------------

    async def upsert(
        self,
        chunk_id: str,
        vector: list[float],
        metadata: dict,
    ) -> None:
        """
        درج یا به‌روزرسانی یک بردار.

        اگر chunk_id از قبل وجود داشته باشد، بردار آن جایگزین می‌شود
        (برای re-embedding پس از تغییر مدل).

        Args:
            chunk_id: شناسه chunk مرتبط
            vector:   بردار embedding
            metadata: باید شامل model_name باشد

        Raises:
            ValueError: اگر chunk_id در جدول chunks وجود نداشته باشد
        """
        model_name = metadata.get("model_name", "unknown")

        # بررسی وجود embedding قبلی
        existing = await self._session.execute(
            select(EmbeddingORM).where(EmbeddingORM.chunk_id == chunk_id)
        )
        orm_obj = existing.scalar_one_or_none()

        if orm_obj:
            # به‌روزرسانی بردار موجود
            orm_obj.vector = vector
            orm_obj.model_name = model_name
            await self._session.flush()
        else:
            # درج بردار جدید
            new_embedding = EmbeddingORM(
                chunk_id=chunk_id,
                vector=vector,
                model_name=model_name,
            )
            self._session.add(new_embedding)
            await self._session.flush()

    # ------------------------------------------------------------------
    # IVectorDB — search (ANN با cosine similarity)
    # ------------------------------------------------------------------

    async def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict,
    ) -> list[VectorSearchResult]:
        """
        جستجوی تقریبی نزدیک‌ترین‌ها با cosine similarity.

        از operator  <=>  pgvector (cosine distance) استفاده می‌کند.
        نتایج بر اساس similarity score مرتب‌شده برمی‌گردند (بالاترین = مرتبط‌ترین).

        Args:
            query_vector: بردار query پس از embed_query()
            top_k:        تعداد نتایج مورد نیاز
            filters:      باید tenant_id و workspace_id داشته باشد

        Returns:
            لیست VectorSearchResult مرتب‌شده (بهترین ابتدا)
        """
        tenant_id = filters.get("tenant_id")
        workspace_id = filters.get("workspace_id")

        if not tenant_id or not workspace_id:
            raise ValueError(
                "filters باید شامل tenant_id و workspace_id باشد (ایزولاسیون داده)"
            )

        # query با JOIN روی chunks برای دریافت متادیتا در یک round-trip
        # (1 - distance) را به‌عنوان similarity score محاسبه می‌کنیم
        vector_literal = f"[{','.join(str(v) for v in query_vector)}]"

        stmt = (
            select(
                EmbeddingORM.chunk_id,
                ChunkORM.document_id,
                ChunkORM.workspace_id,
                ChunkORM.tenant_id,
                (
                    text(f"1 - (embeddings.vector <=> '{vector_literal}'::vector)")
                ).label("similarity"),
            )
            .join(ChunkORM, EmbeddingORM.chunk_id == ChunkORM.id)
            .where(
                ChunkORM.tenant_id == tenant_id,
                ChunkORM.workspace_id == workspace_id,
            )
            .order_by(text(f"embeddings.vector <=> '{vector_literal}'::vector"))
            .limit(top_k)
        )

        result = await self._session.execute(stmt)
        rows = result.all()

        return [
            VectorSearchResult(
                chunk_id=row.chunk_id,
                score=float(row.similarity),
                metadata={
                    "document_id": row.document_id,
                    "workspace_id": row.workspace_id,
                    "tenant_id": row.tenant_id,
                },
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # IVectorDB — delete
    # ------------------------------------------------------------------

    async def delete(self, chunk_id: str) -> None:
        """
        حذف بردار یک chunk مشخص.

        این متد معمولاً از طریق CASCADE هنگام حذف chunk صدا زده می‌شود،
        اما برای re-indexing مستقل نیز قابل استفاده است.

        Args:
            chunk_id: شناسه chunk
        """
        await self._session.execute(
            delete(EmbeddingORM).where(EmbeddingORM.chunk_id == chunk_id)
        )

    # ------------------------------------------------------------------
    # متدهای اضافی خاص این پیاده‌سازی
    # ------------------------------------------------------------------

    async def bulk_upsert(
        self,
        embeddings: list[Embedding],
    ) -> int:
        """
        upsert دسته‌ای برای ذخیره‌سازی بهینه embedding‌ها.

        به‌جای N تراکنش جداگانه، همه را در یک flush می‌نویسد.

        Args:
            embeddings: لیست Embedding domain objects

        Returns:
            تعداد embedding‌های ذخیره‌شده
        """
        count = 0
        for emb in embeddings:
            await self.upsert(
                chunk_id=emb.chunk_id,
                vector=emb.vector,
                metadata={"model_name": emb.model_name},
            )
            count += 1
        return count

    async def get_by_chunk_id(self, chunk_id: str) -> Optional[Embedding]:
        """
        خواندن embedding یک chunk مشخص.

        Args:
            chunk_id: شناسه chunk

        Returns:
            Embedding domain object یا None
        """
        result = await self._session.execute(
            select(EmbeddingORM).where(EmbeddingORM.chunk_id == chunk_id)
        )
        orm_obj = result.scalar_one_or_none()
        return orm_obj.to_domain() if orm_obj else None

    async def delete_by_document(
        self, document_id: str, tenant_id: str
    ) -> int:
        """
        حذف تمام embedding‌های مربوط به یک سند.

        برای re-indexing سند استفاده می‌شود.

        Args:
            document_id: شناسه سند
            tenant_id:   ایزولاسیون tenant

        Returns:
            تعداد embedding‌های حذف‌شده
        """
        # chunk_id‌های متعلق به این سند را می‌گیریم
        chunk_ids_result = await self._session.execute(
            select(ChunkORM.id).where(
                ChunkORM.document_id == document_id,
                ChunkORM.tenant_id == tenant_id,
            )
        )
        chunk_ids = [row[0] for row in chunk_ids_result.all()]

        if not chunk_ids:
            return 0

        result = await self._session.execute(
            delete(EmbeddingORM)
            .where(EmbeddingORM.chunk_id.in_(chunk_ids))
            .returning(EmbeddingORM.id)
        )
        deleted_ids = result.scalars().all()
        return len(deleted_ids)

    async def get_chunks_with_content(
        self,
        chunk_ids: list[str],
        tenant_id: str,
    ) -> list[Chunk]:
        """
        بارگذاری chunk‌ها با محتوای متنی برای مرحله context assembly.

        Args:
            chunk_ids: لیست شناسه‌های chunk برگشتی از search()
            tenant_id: ایزولاسیون tenant

        Returns:
            لیست Chunk domain objects به همان ترتیب chunk_ids
        """
        if not chunk_ids:
            return []

        result = await self._session.execute(
            select(ChunkORM).where(
                ChunkORM.id.in_(chunk_ids),
                ChunkORM.tenant_id == tenant_id,
            )
        )
        orm_chunks = {row.id: row for row in result.scalars().all()}

        # حفظ ترتیب اصلی chunk_ids (مهم برای reranking)
        return [
            orm_chunks[cid].to_domain()
            for cid in chunk_ids
            if cid in orm_chunks
        ]
