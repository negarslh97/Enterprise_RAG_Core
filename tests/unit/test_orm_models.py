"""
Unit Tests — ORM Model Conversions

تست تبدیل دوطرفه ORM ↔ Domain Model.
این تست‌ها بدون دیتابیس واقعی اجرا می‌شوند.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pytest

from core.models.domain import (
    Chunk,
    Document,
    DocumentStatus,
    Embedding,
    Feedback,
    RetrievalSession,
    SourceType,
    Tenant,
    TenantStatus,
    Workspace,
)
from storage.orm_models import (
    ChunkORM,
    DocumentORM,
    EmbeddingORM,
    FeedbackORM,
    RetrievalSessionORM,
    TenantORM,
    WorkspaceORM,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _uid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


# ---------------------------------------------------------------------------
# Tenant
# ---------------------------------------------------------------------------


class TestTenantORM:

    def test_from_domain_roundtrip(self):
        """تبدیل Domain → ORM → Domain باید اطلاعات را کامل حفظ کند."""
        tenant = Tenant(name="acme-corp", status=TenantStatus.ACTIVE)
        orm = TenantORM.from_domain(tenant)

        assert orm.id == tenant.tenant_id
        assert orm.name == tenant.name
        assert orm.status == "active"

        restored = orm.to_domain()
        assert restored.tenant_id == tenant.tenant_id
        assert restored.name == tenant.name
        assert restored.status == TenantStatus.ACTIVE

    def test_suspended_status(self):
        tenant = Tenant(name="suspended-co", status=TenantStatus.SUSPENDED)
        orm = TenantORM.from_domain(tenant)
        assert orm.status == "suspended"
        assert orm.to_domain().status == TenantStatus.SUSPENDED


# ---------------------------------------------------------------------------
# Workspace
# ---------------------------------------------------------------------------


class TestWorkspaceORM:

    def test_from_domain_roundtrip(self):
        tenant_id = _uid()
        workspace = Workspace(tenant_id=tenant_id, name="default")
        orm = WorkspaceORM.from_domain(workspace)

        assert orm.id == workspace.workspace_id
        assert orm.tenant_id == tenant_id
        assert orm.name == "default"

        restored = orm.to_domain()
        assert restored.workspace_id == workspace.workspace_id
        assert restored.tenant_id == tenant_id


# ---------------------------------------------------------------------------
# Document
# ---------------------------------------------------------------------------


class TestDocumentORM:

    def _make_document(self, **kwargs) -> Document:
        defaults = dict(
            workspace_id=_uid(),
            tenant_id=_uid(),
            title="Test Document",
            source_type=SourceType.PDF,
            status=DocumentStatus.PENDING,
            tags=["medical", "2024"],
        )
        defaults.update(kwargs)
        return Document(**defaults)

    def test_from_domain_roundtrip(self):
        doc = self._make_document()
        orm = DocumentORM.from_domain(doc)

        assert orm.id == doc.document_id
        assert orm.source_type == "pdf"
        assert orm.status == "pending"
        assert orm.tags == ["medical", "2024"]

        restored = orm.to_domain()
        assert restored.document_id == doc.document_id
        assert restored.source_type == SourceType.PDF
        assert restored.status == DocumentStatus.PENDING
        assert restored.tags == ["medical", "2024"]

    def test_indexed_status(self):
        doc = self._make_document(status=DocumentStatus.INDEXED, checksum="abc123")
        orm = DocumentORM.from_domain(doc)
        assert orm.status == "indexed"
        assert orm.checksum == "abc123"
        restored = orm.to_domain()
        assert restored.status == DocumentStatus.INDEXED

    def test_all_source_types(self):
        for src in SourceType:
            doc = self._make_document(source_type=src)
            orm = DocumentORM.from_domain(doc)
            restored = orm.to_domain()
            assert restored.source_type == src

    def test_empty_tags_default(self):
        doc = self._make_document(tags=[])
        orm = DocumentORM.from_domain(doc)
        restored = orm.to_domain()
        assert restored.tags == []


# ---------------------------------------------------------------------------
# Chunk
# ---------------------------------------------------------------------------


class TestChunkORM:

    def test_from_domain_roundtrip(self):
        chunk = Chunk(
            document_id=_uid(),
            workspace_id=_uid(),
            tenant_id=_uid(),
            content="بیمار دچار درد قفسه سینه شده است.",
            chunk_index=3,
            token_count=12,
        )
        orm = ChunkORM.from_domain(chunk)

        assert orm.id == chunk.chunk_id
        assert orm.content == chunk.content
        assert orm.chunk_index == 3
        assert orm.token_count == 12

        restored = orm.to_domain()
        assert restored.chunk_id == chunk.chunk_id
        assert restored.content == chunk.content
        assert restored.chunk_index == 3

    def test_tenant_isolation_fields_preserved(self):
        """tenant_id و workspace_id باید در ORM حفظ شوند."""
        t_id = _uid()
        w_id = _uid()
        chunk = Chunk(
            document_id=_uid(),
            workspace_id=w_id,
            tenant_id=t_id,
            content="test",
            chunk_index=0,
            token_count=1,
        )
        orm = ChunkORM.from_domain(chunk)
        assert orm.tenant_id == t_id
        assert orm.workspace_id == w_id
        restored = orm.to_domain()
        assert restored.tenant_id == t_id
        assert restored.workspace_id == w_id


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------


class TestEmbeddingORM:

    def test_from_domain_roundtrip(self):
        vector = [0.1, 0.2, 0.3, -0.4, 0.5]
        emb = Embedding(
            chunk_id=_uid(),
            vector=vector,
            model_name="text-embedding-3-small",
        )
        orm = EmbeddingORM.from_domain(emb)

        assert orm.chunk_id == emb.chunk_id
        assert orm.model_name == "text-embedding-3-small"
        # vector در ORM به‌صورت list ذخیره می‌شود
        assert list(orm.vector) == vector

        restored = orm.to_domain()
        assert restored.embedding_id == emb.embedding_id
        assert restored.vector == vector
        assert restored.model_name == "text-embedding-3-small"


# ---------------------------------------------------------------------------
# RetrievalSession
# ---------------------------------------------------------------------------


class TestRetrievalSessionORM:

    def test_from_domain_roundtrip(self):
        chunk_ids = [_uid(), _uid(), _uid()]
        scores = [0.95, 0.87, 0.72]

        session = RetrievalSession(
            workspace_id=_uid(),
            tenant_id=_uid(),
            query="علائم دیابت نوع ۲ چیست؟",
            retrieved_chunks=chunk_ids,
            scores=scores,
        )
        orm = RetrievalSessionORM.from_domain(session)

        # scores در ORM به‌صورت string ARRAY ذخیره می‌شود
        assert all(isinstance(s, str) for s in orm.scores)

        restored = orm.to_domain()
        assert restored.session_id == session.session_id
        assert restored.query == session.query
        assert restored.retrieved_chunks == chunk_ids
        assert len(restored.scores) == 3
        assert abs(restored.scores[0] - 0.95) < 1e-9

    def test_empty_results(self):
        session = RetrievalSession(
            workspace_id=_uid(),
            tenant_id=_uid(),
            query="query with no results",
            retrieved_chunks=[],
            scores=[],
        )
        orm = RetrievalSessionORM.from_domain(session)
        restored = orm.to_domain()
        assert restored.retrieved_chunks == []
        assert restored.scores == []


# ---------------------------------------------------------------------------
# Feedback
# ---------------------------------------------------------------------------


class TestFeedbackORM:

    def test_positive_feedback(self):
        fb = Feedback(session_id=_uid(), rating=1, comment="پاسخ عالی بود")
        orm = FeedbackORM.from_domain(fb)
        assert orm.rating == 1
        assert orm.comment == "پاسخ عالی بود"
        restored = orm.to_domain()
        assert restored.rating == 1
        assert restored.comment == "پاسخ عالی بود"

    def test_negative_feedback_no_comment(self):
        fb = Feedback(session_id=_uid(), rating=-1, comment=None)
        orm = FeedbackORM.from_domain(fb)
        assert orm.rating == -1
        assert orm.comment is None
        restored = orm.to_domain()
        assert restored.comment is None

    def test_neutral_feedback(self):
        fb = Feedback(session_id=_uid(), rating=0)
        orm = FeedbackORM.from_domain(fb)
        assert orm.rating == 0
