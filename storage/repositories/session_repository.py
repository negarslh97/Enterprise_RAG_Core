"""
Session & Feedback Repositories

RetrievalSessionRepository: لاگ عملیات بازیابی برای ارزیابی و observability
FeedbackRepository:         بازخورد کاربران — ورودی برای ارزیابی کیفیت پاسخ‌ها
"""

from __future__ import annotations

from typing import Optional, Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.models.domain import Feedback, RetrievalSession
from storage.orm_models import FeedbackORM, RetrievalSessionORM
from storage.repositories.base_repository import BaseRepository


# ---------------------------------------------------------------------------
# RetrievalSession Repository
# ---------------------------------------------------------------------------


class RetrievalSessionRepository(BaseRepository[RetrievalSessionORM, RetrievalSession]):
    """
    مدیریت لاگ session‌های بازیابی.

    هر بار که کاربر query می‌فرستد، یک RetrievalSession ثبت می‌شود
    تا بتوان کیفیت retrieval را با RAGAS ارزیابی کرد.
    """

    orm_class = RetrievalSessionORM

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    async def create(self, retrieval_session: RetrievalSession) -> RetrievalSession:
        """
        ثبت یک session بازیابی جدید.

        Args:
            retrieval_session: Domain object

        Returns:
            RetrievalSession ذخیره‌شده
        """
        orm_obj = RetrievalSessionORM.from_domain(retrieval_session)
        saved = await self.add(orm_obj)
        return saved.to_domain()

    async def get_by_id(
        self, session_id: str, tenant_id: str
    ) -> Optional[RetrievalSession]:
        """
        Session را با ایزولاسیون tenant می‌خواند.

        Args:
            session_id: شناسه session
            tenant_id:  ایزولاسیون tenant

        Returns:
            RetrievalSession یا None
        """
        result = await self._session.execute(
            select(RetrievalSessionORM).where(
                RetrievalSessionORM.id == session_id,
                RetrievalSessionORM.tenant_id == tenant_id,
            )
        )
        orm_obj = result.scalar_one_or_none()
        return orm_obj.to_domain() if orm_obj else None

    async def list_by_workspace(
        self,
        workspace_id: str,
        tenant_id: str,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[RetrievalSession]:
        """
        فهرست session‌های یک workspace — برای dashboard ارزیابی.

        Args:
            workspace_id: شناسه workspace
            tenant_id:    ایزولاسیون tenant
            limit:        حداکثر نتایج
            offset:       pagination

        Returns:
            لیست RetrievalSession objects مرتب‌شده (جدیدترین اول)
        """
        result = await self._session.execute(
            select(RetrievalSessionORM)
            .where(
                RetrievalSessionORM.workspace_id == workspace_id,
                RetrievalSessionORM.tenant_id == tenant_id,
            )
            .order_by(RetrievalSessionORM.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return [row.to_domain() for row in result.scalars().all()]


# ---------------------------------------------------------------------------
# Feedback Repository
# ---------------------------------------------------------------------------


class FeedbackRepository(BaseRepository[FeedbackORM, Feedback]):
    """
    مدیریت بازخوردهای کاربران.

    بازخوردها به session_id متصل هستند تا بتوان correlation را تحلیل کرد.
    """

    orm_class = FeedbackORM

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    async def create(self, feedback: Feedback) -> Feedback:
        """
        ثبت یک بازخورد جدید.

        Args:
            feedback: Feedback domain object

        Returns:
            Feedback ذخیره‌شده
        """
        orm_obj = FeedbackORM.from_domain(feedback)
        saved = await self.add(orm_obj)
        return saved.to_domain()

    async def get_by_session(
        self, session_id: str
    ) -> Sequence[Feedback]:
        """
        تمام بازخوردهای یک session را برمی‌گرداند.

        Args:
            session_id: شناسه retrieval session

        Returns:
            لیست Feedback objects
        """
        result = await self._session.execute(
            select(FeedbackORM)
            .where(FeedbackORM.session_id == session_id)
            .order_by(FeedbackORM.created_at.asc())
        )
        return [row.to_domain() for row in result.scalars().all()]
