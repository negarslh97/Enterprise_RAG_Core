"""Initial migration — create all tables and enable pgvector

Revision ID: 0001_initial
Revises: 
Create Date: 2025-01-01 00:00:00.000000

این migration:
  ۱. Extension  pgvector را در PostgreSQL فعال می‌کند
  ۲. Enum types مورد نیاز را می‌سازد
  ۳. تمام جداول اصلی را با index‌های مناسب ایجاد می‌کند
  ۴. IVFFLAT index برای جستجوی تقریبی بردارها می‌سازد

نکته: برای production، IVFFLAT index باید پس از بارگذاری داده‌ها ساخته شود.
      در اینجا برای سهولت توسعه همزمان با جدول ساخته می‌شود.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers
revision: str = "0001_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


# ---------------------------------------------------------------------------
# Upgrade
# ---------------------------------------------------------------------------


def upgrade() -> None:
    # ── Extension pgvector ───────────────────────────────────────────────
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    # ── Enum Types ───────────────────────────────────────────────────────
    tenant_status = postgresql.ENUM(
        "active", "suspended", "deleted",
        name="tenant_status_enum",
        create_type=True,
    )
    tenant_status.create(op.get_bind(), checkfirst=True)

    source_type = postgresql.ENUM(
        "pdf", "docx", "txt", "html", "api",
        name="source_type_enum",
        create_type=True,
    )
    source_type.create(op.get_bind(), checkfirst=True)

    document_status = postgresql.ENUM(
        "pending", "processing", "indexed", "failed",
        name="document_status_enum",
        create_type=True,
    )
    document_status.create(op.get_bind(), checkfirst=True)

    # ── Table: tenants ───────────────────────────────────────────────────
    op.create_table(
        "tenants",
        sa.Column("id", postgresql.UUID(as_uuid=False), primary_key=True),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column(
            "status",
            postgresql.ENUM(
                "active", "suspended", "deleted",
                name="tenant_status_enum",
                create_type=False,
            ),
            nullable=False,
            server_default="active",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("NOW()"),
        ),
    )

    # ── Table: workspaces ────────────────────────────────────────────────
    op.create_table(
        "workspaces",
        sa.Column("id", postgresql.UUID(as_uuid=False), primary_key=True),
        sa.Column(
            "tenant_id",
            postgresql.UUID(as_uuid=False),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("name", sa.String(255), nullable=False),
        sa.UniqueConstraint("tenant_id", "name", name="uq_workspace_tenant_name"),
    )
    op.create_index("ix_workspaces_tenant_id", "workspaces", ["tenant_id"])

    # ── Table: documents ─────────────────────────────────────────────────
    op.create_table(
        "documents",
        sa.Column("id", postgresql.UUID(as_uuid=False), primary_key=True),
        sa.Column(
            "workspace_id",
            postgresql.UUID(as_uuid=False),
            sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=False), nullable=False),
        sa.Column("title", sa.String(512), nullable=False),
        sa.Column(
            "source_type",
            postgresql.ENUM(
                "pdf", "docx", "txt", "html", "api",
                name="source_type_enum",
                create_type=False,
            ),
            nullable=False,
        ),
        sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column(
            "status",
            postgresql.ENUM(
                "pending", "processing", "indexed", "failed",
                name="document_status_enum",
                create_type=False,
            ),
            nullable=False,
            server_default="pending",
        ),
        sa.Column("checksum", sa.String(64), nullable=True),
        sa.Column(
            "tags",
            postgresql.ARRAY(sa.Text()),
            nullable=False,
            server_default="{}",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("NOW()"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("NOW()"),
        ),
    )
    op.create_index("ix_documents_workspace_id", "documents", ["workspace_id"])
    op.create_index("ix_documents_tenant_id", "documents", ["tenant_id"])
    op.create_index("ix_documents_status", "documents", ["status"])
    op.create_index("ix_documents_checksum", "documents", ["checksum"])

    # ── Table: chunks ────────────────────────────────────────────────────
    op.create_table(
        "chunks",
        sa.Column("id", postgresql.UUID(as_uuid=False), primary_key=True),
        sa.Column(
            "document_id",
            postgresql.UUID(as_uuid=False),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=False), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=False), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
    )
    op.create_index("ix_chunks_document_id", "chunks", ["document_id"])
    op.create_index(
        "ix_chunks_workspace_tenant", "chunks", ["workspace_id", "tenant_id"]
    )

    # ── Table: embeddings (pgvector) ──────────────────────────────────────
    op.create_table(
        "embeddings",
        sa.Column("id", postgresql.UUID(as_uuid=False), primary_key=True),
        sa.Column(
            "chunk_id",
            postgresql.UUID(as_uuid=False),
            sa.ForeignKey("chunks.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        # ستون vector با ابعاد 1536 (text-embedding-3-small)
        # اگر مدل تغییر کند، یک migration جدید برای تغییر ابعاد نیاز است
        sa.Column(
            "vector",
            sa.Text(),  # placeholder — توسط raw SQL جایگزین می‌شود
            nullable=False,
        ),
        sa.Column("model_name", sa.String(128), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("NOW()"),
        ),
    )

    # ایجاد ستون vector با نوع pgvector — SQLAlchemy نوع native ندارد
    op.execute("ALTER TABLE embeddings ALTER COLUMN vector TYPE vector(1536) USING vector::vector(1536)")

    op.create_index("ix_embeddings_chunk_id", "embeddings", ["chunk_id"])

    # IVFFLAT index برای جستجوی تقریبی سریع (cosine distance)
    # lists=100 مناسب برای تا ~1M رکورد — برای production تنظیم شود
    op.execute(
        """
        CREATE INDEX ix_embeddings_vector_ivfflat
        ON embeddings
        USING ivfflat (vector vector_cosine_ops)
        WITH (lists = 100)
        """
    )

    # ── Table: retrieval_sessions ─────────────────────────────────────────
    op.create_table(
        "retrieval_sessions",
        sa.Column("id", postgresql.UUID(as_uuid=False), primary_key=True),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=False), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=False), nullable=False),
        sa.Column("query", sa.Text(), nullable=False),
        sa.Column(
            "retrieved_chunks",
            postgresql.ARRAY(sa.Text()),
            nullable=False,
            server_default="{}",
        ),
        sa.Column(
            "scores",
            postgresql.ARRAY(sa.Text()),
            nullable=False,
            server_default="{}",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("NOW()"),
        ),
    )
    op.create_index(
        "ix_retrieval_sessions_workspace_tenant",
        "retrieval_sessions",
        ["workspace_id", "tenant_id"],
    )
    op.create_index(
        "ix_retrieval_sessions_created_at", "retrieval_sessions", ["created_at"]
    )

    # ── Table: feedbacks ─────────────────────────────────────────────────
    op.create_table(
        "feedbacks",
        sa.Column("id", postgresql.UUID(as_uuid=False), primary_key=True),
        sa.Column(
            "session_id",
            postgresql.UUID(as_uuid=False),
            sa.ForeignKey("retrieval_sessions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("rating", sa.Integer(), nullable=False),
        sa.Column("comment", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("NOW()"),
        ),
        sa.CheckConstraint("rating IN (-1, 0, 1)", name="ck_feedback_rating_range"),
    )
    op.create_index("ix_feedbacks_session_id", "feedbacks", ["session_id"])

    # ── Trigger: updated_at auto-update برای documents ───────────────────
    op.execute(
        """
        CREATE OR REPLACE FUNCTION update_updated_at_column()
        RETURNS TRIGGER AS $$
        BEGIN
            NEW.updated_at = NOW();
            RETURN NEW;
        END;
        $$ language 'plpgsql'
        """
    )
    op.execute(
        """
        CREATE TRIGGER trigger_documents_updated_at
        BEFORE UPDATE ON documents
        FOR EACH ROW
        EXECUTE FUNCTION update_updated_at_column()
        """
    )


# ---------------------------------------------------------------------------
# Downgrade
# ---------------------------------------------------------------------------


def downgrade() -> None:
    # حذف به ترتیب معکوس (رعایت foreign key constraints)

    op.execute("DROP TRIGGER IF EXISTS trigger_documents_updated_at ON documents")
    op.execute("DROP FUNCTION IF EXISTS update_updated_at_column()")

    op.drop_index("ix_feedbacks_session_id", table_name="feedbacks")
    op.drop_table("feedbacks")

    op.drop_index("ix_retrieval_sessions_created_at", table_name="retrieval_sessions")
    op.drop_index("ix_retrieval_sessions_workspace_tenant", table_name="retrieval_sessions")
    op.drop_table("retrieval_sessions")

    op.drop_index("ix_embeddings_vector_ivfflat", table_name="embeddings")
    op.drop_index("ix_embeddings_chunk_id", table_name="embeddings")
    op.drop_table("embeddings")

    op.drop_index("ix_chunks_workspace_tenant", table_name="chunks")
    op.drop_index("ix_chunks_document_id", table_name="chunks")
    op.drop_table("chunks")

    op.drop_index("ix_documents_checksum", table_name="documents")
    op.drop_index("ix_documents_status", table_name="documents")
    op.drop_index("ix_documents_tenant_id", table_name="documents")
    op.drop_index("ix_documents_workspace_id", table_name="documents")
    op.drop_table("documents")

    op.drop_index("ix_workspaces_tenant_id", table_name="workspaces")
    op.drop_table("workspaces")

    op.drop_table("tenants")

    # حذف Enum types
    op.execute("DROP TYPE IF EXISTS document_status_enum")
    op.execute("DROP TYPE IF EXISTS source_type_enum")
    op.execute("DROP TYPE IF EXISTS tenant_status_enum")

    # توجه: pgvector extension را حذف نمی‌کنیم چون ممکن است جاهای دیگر استفاده شود
    # op.execute("DROP EXTENSION IF EXISTS vector")
