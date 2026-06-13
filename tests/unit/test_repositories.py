"""
Integration Tests — Repository Layer

این تست‌ها با SQLite in-memory اجرا می‌شوند (بدون pgvector).
هدف: تست منطق Repository و ORM mapping بدون نیاز به PostgreSQL واقعی.

تست‌های VectorRepository (که به pgvector نیاز دارند) در
tests/integration/test_vector_repository.py جداگانه آمده‌اند
و به Docker با pgvector نیاز دارند.

اجرا:
    pytest tests/unit/test_repositories.py -v
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import AsyncGenerator

import pytest
import pytest_asyncio
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from core.models.domain import (
    Chunk,
    Document,
    DocumentStatus,
    Feedback,
    RetrievalSession,
    SourceType,
    Tenant,
    Workspace,
)
from storage.orm_models import Base
from storage.repositories.chunk_repository import ChunkRepository
from storage.repositories.doc_repository import DocumentRepository
from storage.repositories.session_repository import (
    FeedbackRepository,
    RetrievalSessionRepository,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _uid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


@pytest_asyncio.fixture(scope="function")
async def async_session() -> AsyncGenerator[AsyncSession, None]:
    """
    AsyncSession با SQLite in-memory برای تست‌های ایزوله.

    هر تابع تست یک DB تمیز می‌گیرد (scope=function).
    """
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=False,
    )

    # SQLite از برخی types پشتیبانی نمی‌کند — ORM را با ARRAY emulate می‌کنیم
    # با استفاده از JSON برای ARRAY fields در SQLite
    async with engine.begin() as conn:
        # ساخت جداول بدون pgvector (SQLite compatible)
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    async with factory() as session:
        yield session
        await session.rollback()

    await engine.dispose()


@pytest_asyncio.fixture
async def tenant_id() -> str:
    return _uid()


@pytest_asyncio.fixture
async def workspace_id() -> str:
    return _uid()


# ---------------------------------------------------------------------------
# Helper builders
# ---------------------------------------------------------------------------


def make_document(tenant_id: str, workspace_id: str, **kwargs) -> Document:
    defaults = dict(
        workspace_id=workspace_id,
        tenant_id=tenant_id,
        title="Test Document",
        source_type=SourceType.PDF,
        status=DocumentStatus.PENDING,
        tags=[],
    )
    defaults.update(kwargs)
    return Document(**defaults)


def make_chunk(
    document_id: str, tenant_id: str, workspace_id: str, index: int = 0, **kwargs
) -> Chunk:
    defaults = dict(
        document_id=document_id,
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        content=f"chunk content {index}",
        chunk_index=index,
        token_count=10 + index,
    )
    defaults.update(kwargs)
    return Chunk(**defaults)


# ---------------------------------------------------------------------------
# DocumentRepository Tests
# ---------------------------------------------------------------------------


class TestDocumentRepository:

    @pytest.mark.asyncio
    async def test_create_and_get(self, async_session, tenant_id, workspace_id):
        """ذخیره و خواندن سند با tenant isolation."""
        repo = DocumentRepository(async_session)
        doc = make_document(tenant_id, workspace_id, title="Medical Report")

        saved = await repo.create(doc)
        assert saved.document_id == doc.document_id
        assert saved.title == "Medical Report"

        fetched = await repo.get_by_id(doc.document_id, tenant_id)
        assert fetched is not None
        assert fetched.title == "Medical Report"
        assert fetched.source_type == SourceType.PDF

    @pytest.mark.asyncio
    async def test_get_with_wrong_tenant_returns_none(
        self, async_session, tenant_id, workspace_id
    ):
        """سند با tenant اشتباه نباید برگردد — tenant isolation."""
        repo = DocumentRepository(async_session)
        doc = make_document(tenant_id, workspace_id)
        await repo.create(doc)

        wrong_tenant = _uid()
        result = await repo.get_by_id(doc.document_id, wrong_tenant)
        assert result is None

    @pytest.mark.asyncio
    async def test_update_status(self, async_session, tenant_id, workspace_id):
        """تغییر وضعیت سند."""
        repo = DocumentRepository(async_session)
        doc = make_document(tenant_id, workspace_id)
        await repo.create(doc)

        success = await repo.update_status(
            doc.document_id, tenant_id, DocumentStatus.INDEXED
        )
        assert success is True

        fetched = await repo.get_by_id(doc.document_id, tenant_id)
        assert fetched.status == DocumentStatus.INDEXED

    @pytest.mark.asyncio
    async def test_update_checksum(self, async_session, tenant_id, workspace_id):
        """ذخیره checksum پس از محاسبه."""
        repo = DocumentRepository(async_session)
        doc = make_document(tenant_id, workspace_id)
        await repo.create(doc)

        success = await repo.update_checksum(
            doc.document_id, tenant_id, "sha256:abc123"
        )
        assert success is True

        fetched = await repo.get_by_id(doc.document_id, tenant_id)
        assert fetched.checksum == "sha256:abc123"

    @pytest.mark.asyncio
    async def test_find_by_checksum(self, async_session, tenant_id, workspace_id):
        """تشخیص سند تکراری از طریق checksum."""
        repo = DocumentRepository(async_session)
        doc = make_document(tenant_id, workspace_id)
        await repo.create(doc)
        await repo.update_checksum(doc.document_id, tenant_id, "sha256:deadbeef")

        found = await repo.find_by_checksum("sha256:deadbeef", workspace_id, tenant_id)
        assert found is not None
        assert found.document_id == doc.document_id

        not_found = await repo.find_by_checksum("sha256:notexist", workspace_id, tenant_id)
        assert not_found is None

    @pytest.mark.asyncio
    async def test_list_by_workspace(self, async_session, tenant_id, workspace_id):
        """فهرست اسناد یک workspace."""
        repo = DocumentRepository(async_session)
        for i in range(3):
            await repo.create(make_document(tenant_id, workspace_id, title=f"Doc {i}"))

        # سند workspace دیگر
        other_ws = _uid()
        await repo.create(make_document(tenant_id, other_ws, title="Other WS Doc"))

        docs = await repo.list_by_workspace(workspace_id, tenant_id)
        assert len(docs) == 3
        assert all(d.workspace_id == workspace_id for d in docs)

    @pytest.mark.asyncio
    async def test_list_by_workspace_with_status_filter(
        self, async_session, tenant_id, workspace_id
    ):
        """فیلتر بر اساس status."""
        repo = DocumentRepository(async_session)
        pending = make_document(tenant_id, workspace_id, status=DocumentStatus.PENDING)
        indexed = make_document(tenant_id, workspace_id, status=DocumentStatus.INDEXED)
        await repo.create(pending)
        await repo.create(indexed)

        pending_docs = await repo.list_by_workspace(
            workspace_id, tenant_id, status=DocumentStatus.PENDING
        )
        assert len(pending_docs) == 1
        assert pending_docs[0].status == DocumentStatus.PENDING

    @pytest.mark.asyncio
    async def test_delete(self, async_session, tenant_id, workspace_id):
        """حذف سند."""
        repo = DocumentRepository(async_session)
        doc = make_document(tenant_id, workspace_id)
        await repo.create(doc)

        success = await repo.delete(doc.document_id, tenant_id)
        assert success is True

        fetched = await repo.get_by_id(doc.document_id, tenant_id)
        assert fetched is None

    @pytest.mark.asyncio
    async def test_delete_wrong_tenant_fails(
        self, async_session, tenant_id, workspace_id
    ):
        """حذف با tenant اشتباه باید ناموفق باشد."""
        repo = DocumentRepository(async_session)
        doc = make_document(tenant_id, workspace_id)
        await repo.create(doc)

        success = await repo.delete(doc.document_id, _uid())
        assert success is False

        # سند هنوز باید وجود داشته باشد
        fetched = await repo.get_by_id(doc.document_id, tenant_id)
        assert fetched is not None


# ---------------------------------------------------------------------------
# ChunkRepository Tests
# ---------------------------------------------------------------------------


class TestChunkRepository:

    @pytest.mark.asyncio
    async def test_create_and_get(self, async_session, tenant_id, workspace_id):
        """ذخیره و خواندن chunk."""
        doc_repo = DocumentRepository(async_session)
        chunk_repo = ChunkRepository(async_session)

        doc = await doc_repo.create(make_document(tenant_id, workspace_id))
        chunk = make_chunk(doc.document_id, tenant_id, workspace_id, index=0)
        saved = await chunk_repo.create(chunk)

        assert saved.chunk_id == chunk.chunk_id
        assert saved.content == chunk.content

        fetched = await chunk_repo.get_by_id(chunk.chunk_id, tenant_id)
        assert fetched is not None
        assert fetched.chunk_index == 0

    @pytest.mark.asyncio
    async def test_bulk_create(self, async_session, tenant_id, workspace_id):
        """ذخیره دسته‌ای — بهینگی."""
        doc_repo = DocumentRepository(async_session)
        chunk_repo = ChunkRepository(async_session)

        doc = await doc_repo.create(make_document(tenant_id, workspace_id))
        chunks = [
            make_chunk(doc.document_id, tenant_id, workspace_id, index=i)
            for i in range(5)
        ]
        saved = await chunk_repo.bulk_create(chunks)

        assert len(saved) == 5
        assert [c.chunk_index for c in saved] == [0, 1, 2, 3, 4]

    @pytest.mark.asyncio
    async def test_get_by_document_ordered(self, async_session, tenant_id, workspace_id):
        """chunk‌ها باید به‌ترتیب chunk_index برگردند."""
        doc_repo = DocumentRepository(async_session)
        chunk_repo = ChunkRepository(async_session)

        doc = await doc_repo.create(make_document(tenant_id, workspace_id))
        # عمداً به ترتیب معکوس اضافه می‌کنیم
        chunks = [
            make_chunk(doc.document_id, tenant_id, workspace_id, index=i)
            for i in [4, 2, 0, 3, 1]
        ]
        await chunk_repo.bulk_create(chunks)

        fetched = await chunk_repo.get_by_document(doc.document_id, tenant_id)
        assert [c.chunk_index for c in fetched] == [0, 1, 2, 3, 4]

    @pytest.mark.asyncio
    async def test_get_many_by_ids_preserves_order(
        self, async_session, tenant_id, workspace_id
    ):
        """ترتیب chunk_ids باید حفظ شود."""
        doc_repo = DocumentRepository(async_session)
        chunk_repo = ChunkRepository(async_session)

        doc = await doc_repo.create(make_document(tenant_id, workspace_id))
        chunks = [
            make_chunk(doc.document_id, tenant_id, workspace_id, index=i)
            for i in range(3)
        ]
        saved = await chunk_repo.bulk_create(chunks)

        # ترتیب معکوس برای تست
        ids_reversed = [saved[2].chunk_id, saved[0].chunk_id, saved[1].chunk_id]
        fetched = await chunk_repo.get_many_by_ids(ids_reversed, tenant_id)

        assert fetched[0].chunk_id == saved[2].chunk_id
        assert fetched[1].chunk_id == saved[0].chunk_id
        assert fetched[2].chunk_id == saved[1].chunk_id

    @pytest.mark.asyncio
    async def test_delete_by_document(self, async_session, tenant_id, workspace_id):
        """حذف تمام chunk‌های یک سند."""
        doc_repo = DocumentRepository(async_session)
        chunk_repo = ChunkRepository(async_session)

        doc = await doc_repo.create(make_document(tenant_id, workspace_id))
        chunks = [
            make_chunk(doc.document_id, tenant_id, workspace_id, index=i)
            for i in range(4)
        ]
        await chunk_repo.bulk_create(chunks)

        deleted_count = await chunk_repo.delete_by_document(doc.document_id, tenant_id)
        assert deleted_count == 4

        remaining = await chunk_repo.get_by_document(doc.document_id, tenant_id)
        assert len(remaining) == 0


# ---------------------------------------------------------------------------
# RetrievalSession & Feedback Repository Tests
# ---------------------------------------------------------------------------


class TestSessionAndFeedbackRepository:

    @pytest.mark.asyncio
    async def test_create_session_and_feedback(
        self, async_session, tenant_id, workspace_id
    ):
        """ثبت session و بازخورد مرتبط."""
        session_repo = RetrievalSessionRepository(async_session)
        feedback_repo = FeedbackRepository(async_session)

        session = RetrievalSession(
            workspace_id=workspace_id,
            tenant_id=tenant_id,
            query="درمان دیابت نوع ۲ چیست؟",
            retrieved_chunks=[_uid(), _uid()],
            scores=[0.9, 0.8],
        )
        saved_session = await session_repo.create(session)
        assert saved_session.session_id == session.session_id

        feedback = Feedback(session_id=saved_session.session_id, rating=1, comment="عالی")
        saved_fb = await feedback_repo.create(feedback)
        assert saved_fb.rating == 1

        feedbacks = await feedback_repo.get_by_session(saved_session.session_id)
        assert len(feedbacks) == 1
        assert feedbacks[0].comment == "عالی"

    @pytest.mark.asyncio
    async def test_session_tenant_isolation(
        self, async_session, tenant_id, workspace_id
    ):
        """session‌های tenant دیگر نباید دیده شوند."""
        session_repo = RetrievalSessionRepository(async_session)

        session = RetrievalSession(
            workspace_id=workspace_id,
            tenant_id=tenant_id,
            query="query text",
            retrieved_chunks=[],
            scores=[],
        )
        await session_repo.create(session)

        # با tenant دیگر نباید پیدا شود
        result = await session_repo.get_by_id(session.session_id, _uid())
        assert result is None

        # با tenant درست باید پیدا شود
        result = await session_repo.get_by_id(session.session_id, tenant_id)
        assert result is not None

    @pytest.mark.asyncio
    async def test_list_sessions_by_workspace(
        self, async_session, tenant_id, workspace_id
    ):
        """فهرست session‌های یک workspace."""
        session_repo = RetrievalSessionRepository(async_session)

        for i in range(3):
            await session_repo.create(
                RetrievalSession(
                    workspace_id=workspace_id,
                    tenant_id=tenant_id,
                    query=f"query {i}",
                    retrieved_chunks=[],
                    scores=[],
                )
            )

        # session workspace دیگر
        await session_repo.create(
            RetrievalSession(
                workspace_id=_uid(),
                tenant_id=tenant_id,
                query="other ws query",
                retrieved_chunks=[],
                scores=[],
            )
        )

        sessions = await session_repo.list_by_workspace(workspace_id, tenant_id)
        assert len(sessions) == 3
