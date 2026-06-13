"""
SQLAlchemy ORM Models — Persistence Layer

این فایل نگاشت (mapping) جداول دیتابیس به کلاس‌های Python را تعریف می‌کند.
این مدل‌ها کاملاً از Domain Models فاز ۱ جدا هستند.
تبدیل دو‌طرفه ORM ↔ Domain از طریق متدهای to_domain() و from_domain() انجام می‌شود.

معماری:
  Domain Model  →  تبادل داده در لایه‌های Business / API
  ORM Model     →  ذخیره‌سازی و خواندن از PostgreSQL
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Enum as SAEnum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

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


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------


class Base(DeclarativeBase):
    """Base class for all ORM models."""
    pass


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


# ---------------------------------------------------------------------------
# ORM Models
# ---------------------------------------------------------------------------


class TenantORM(Base):
    """
    جدول tenants — بالاترین سطح ایزولاسیون داده.

    هر رکورد در سیستم از طریق tenant_id به این جدول متصل است.
    """

    __tablename__ = "tenants"

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(
        SAEnum("active", "suspended", "deleted", name="tenant_status_enum"),
        nullable=False,
        default="active",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    # Relations
    workspaces: Mapped[list["WorkspaceORM"]] = relationship(
        "WorkspaceORM", back_populates="tenant", cascade="all, delete-orphan"
    )

    def to_domain(self) -> Tenant:
        return Tenant(
            tenant_id=self.id,
            name=self.name,
            status=TenantStatus(self.status),
            created_at=self.created_at,
        )

    @staticmethod
    def from_domain(t: Tenant) -> "TenantORM":
        return TenantORM(
            id=t.tenant_id,
            name=t.name,
            status=t.status.value,
            created_at=t.created_at,
        )


class WorkspaceORM(Base):
    """
    جدول workspaces — فضای کاری منطقی درون یک tenant.

    یک tenant می‌تواند چندین workspace (پروژه، دپارتمان) داشته باشد.
    """

    __tablename__ = "workspaces"

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    tenant_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)

    # Relations
    tenant: Mapped["TenantORM"] = relationship("TenantORM", back_populates="workspaces")
    documents: Mapped[list["DocumentORM"]] = relationship(
        "DocumentORM", back_populates="workspace", cascade="all, delete-orphan"
    )

    __table_args__ = (
        UniqueConstraint("tenant_id", "name", name="uq_workspace_tenant_name"),
        Index("ix_workspaces_tenant_id", "tenant_id"),
    )

    def to_domain(self) -> Workspace:
        return Workspace(
            workspace_id=self.id,
            tenant_id=self.tenant_id,
            name=self.name,
        )

    @staticmethod
    def from_domain(w: Workspace) -> "WorkspaceORM":
        return WorkspaceORM(id=w.workspace_id, tenant_id=w.tenant_id, name=w.name)


class DocumentORM(Base):
    """
    جدول documents — متادیتای اسناد ورودی.

    محتوای خام سند اینجا نگهداری نمی‌شود — فقط متادیتا.
    محتوا پس از پردازش به صورت Chunk ذخیره می‌شود.
    """

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    workspace_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False
    )
    tenant_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    source_type: Mapped[str] = mapped_column(
        SAEnum("pdf", "docx", "txt", "html", "api", name="source_type_enum"),
        nullable=False,
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    status: Mapped[str] = mapped_column(
        SAEnum(
            "pending", "processing", "indexed", "failed",
            name="document_status_enum",
        ),
        nullable=False,
        default="pending",
    )
    checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    tags: Mapped[list] = mapped_column(ARRAY(Text), nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    # Relations
    workspace: Mapped["WorkspaceORM"] = relationship(
        "WorkspaceORM", back_populates="documents"
    )
    chunks: Mapped[list["ChunkORM"]] = relationship(
        "ChunkORM", back_populates="document", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_documents_workspace_id", "workspace_id"),
        Index("ix_documents_tenant_id", "tenant_id"),
        Index("ix_documents_status", "status"),
        Index("ix_documents_checksum", "checksum"),
    )

    def to_domain(self) -> Document:
        return Document(
            document_id=self.id,
            workspace_id=self.workspace_id,
            tenant_id=self.tenant_id,
            title=self.title,
            source_type=SourceType(self.source_type),
            version=self.version,
            status=DocumentStatus(self.status),
            checksum=self.checksum,
            tags=self.tags or [],
            created_at=self.created_at,
            updated_at=self.updated_at,
        )

    @staticmethod
    def from_domain(d: Document) -> "DocumentORM":
        return DocumentORM(
            id=d.document_id,
            workspace_id=d.workspace_id,
            tenant_id=d.tenant_id,
            title=d.title,
            source_type=d.source_type.value,
            version=d.version,
            status=d.status.value,
            checksum=d.checksum,
            tags=d.tags,
            created_at=d.created_at,
            updated_at=d.updated_at,
        )


class ChunkORM(Base):
    """
    جدول chunks — واحدهای اتمی متن پس از chunking.

    هر chunk یک بخش از سند است که به‌صورت مستقل embed و index می‌شود.
    فیلدهای tenant_id و workspace_id برای فیلترینگ سریع بدون JOIN نگهداری می‌شوند.
    """

    __tablename__ = "chunks"

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    document_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    workspace_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False)
    tenant_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)

    # Relations
    document: Mapped["DocumentORM"] = relationship("DocumentORM", back_populates="chunks")
    embedding: Mapped["EmbeddingORM | None"] = relationship(
        "EmbeddingORM", back_populates="chunk", uselist=False, cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_chunks_document_id", "document_id"),
        Index("ix_chunks_workspace_tenant", "workspace_id", "tenant_id"),
    )

    def to_domain(self) -> Chunk:
        return Chunk(
            chunk_id=self.id,
            document_id=self.document_id,
            workspace_id=self.workspace_id,
            tenant_id=self.tenant_id,
            content=self.content,
            chunk_index=self.chunk_index,
            token_count=self.token_count,
        )

    @staticmethod
    def from_domain(c: Chunk) -> "ChunkORM":
        return ChunkORM(
            id=c.chunk_id,
            document_id=c.document_id,
            workspace_id=c.workspace_id,
            tenant_id=c.tenant_id,
            content=c.content,
            chunk_index=c.chunk_index,
            token_count=c.token_count,
        )


class EmbeddingORM(Base):
    """
    جدول embeddings — بردارهای متنی ذخیره‌شده با pgvector.

    ستون vector از نوع pgvector است که امکان جستجوی ANN را فراهم می‌کند.
    ابعاد بردار (dimensions) باید با مدل embedding مطابقت داشته باشد.
    """

    __tablename__ = "embeddings"

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    chunk_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("chunks.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,  # هر chunk حداکثر یک embedding دارد
    )
    # Vector column — ابعاد پیش‌فرض 1536 برای text-embedding-3-small
    # در migration واقعی ابعاد از settings خوانده می‌شود
    vector: Mapped[list[float]] = mapped_column(Vector(1536), nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    # Relations
    chunk: Mapped["ChunkORM"] = relationship("ChunkORM", back_populates="embedding")

    __table_args__ = (
        # IVFFLAT index برای جستجوی تقریبی سریع (ANN)
        # تعداد lists را بر اساس حجم داده تنظیم کنید: sqrt(row_count)
        Index(
            "ix_embeddings_vector_ivfflat",
            "vector",
            postgresql_using="ivfflat",
            postgresql_with={"lists": 100},
            postgresql_ops={"vector": "vector_cosine_ops"},
        ),
        Index("ix_embeddings_chunk_id", "chunk_id"),
    )

    def to_domain(self) -> Embedding:
        return Embedding(
            embedding_id=self.id,
            chunk_id=self.chunk_id,
            vector=list(self.vector),
            model_name=self.model_name,
            created_at=self.created_at,
        )

    @staticmethod
    def from_domain(e: Embedding) -> "EmbeddingORM":
        return EmbeddingORM(
            id=e.embedding_id,
            chunk_id=e.chunk_id,
            vector=e.vector,
            model_name=e.model_name,
            created_at=e.created_at,
        )


class RetrievalSessionORM(Base):
    """
    جدول retrieval_sessions — لاگ عملیات بازیابی.

    برای ارزیابی (RAGAS)، رهگیری هزینه توکن و اتصال به Feedback استفاده می‌شود.
    """

    __tablename__ = "retrieval_sessions"

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    workspace_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False)
    tenant_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    retrieved_chunks: Mapped[list] = mapped_column(ARRAY(Text), nullable=False, default=list)
    scores: Mapped[list] = mapped_column(ARRAY(Text), nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    # Relations
    feedbacks: Mapped[list["FeedbackORM"]] = relationship(
        "FeedbackORM", back_populates="session", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_retrieval_sessions_workspace_tenant", "workspace_id", "tenant_id"),
        Index("ix_retrieval_sessions_created_at", "created_at"),
    )

    def to_domain(self) -> RetrievalSession:
        return RetrievalSession(
            session_id=self.id,
            workspace_id=self.workspace_id,
            tenant_id=self.tenant_id,
            query=self.query,
            retrieved_chunks=self.retrieved_chunks or [],
            scores=[float(s) for s in (self.scores or [])],
            created_at=self.created_at,
        )

    @staticmethod
    def from_domain(rs: RetrievalSession) -> "RetrievalSessionORM":
        return RetrievalSessionORM(
            id=rs.session_id,
            workspace_id=rs.workspace_id,
            tenant_id=rs.tenant_id,
            query=rs.query,
            retrieved_chunks=rs.retrieved_chunks,
            scores=[str(s) for s in rs.scores],
            created_at=rs.created_at,
        )


class FeedbackORM(Base):
    """
    جدول feedbacks — بازخورد کاربر به پاسخ‌های تولیدشده.

    به retrieval_session متصل است تا بتوان کیفیت بازیابی را ارزیابی کرد.
    """

    __tablename__ = "feedbacks"

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    session_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("retrieval_sessions.id", ondelete="CASCADE"),
        nullable=False,
    )
    rating: Mapped[int] = mapped_column(Integer, nullable=False)  # -1, 0, 1
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    # Relations
    session: Mapped["RetrievalSessionORM"] = relationship(
        "RetrievalSessionORM", back_populates="feedbacks"
    )

    __table_args__ = (Index("ix_feedbacks_session_id", "session_id"),)

    def to_domain(self) -> Feedback:
        return Feedback(
            feedback_id=self.id,
            session_id=self.session_id,
            rating=self.rating,
            comment=self.comment,
            created_at=self.created_at,
        )

    @staticmethod
    def from_domain(f: Feedback) -> "FeedbackORM":
        return FeedbackORM(
            id=f.feedback_id,
            session_id=f.session_id,
            rating=f.rating,
            comment=f.comment,
            created_at=f.created_at,
        )
