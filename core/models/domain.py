"""
Domain models for the RAG platform.

These are pure Python dataclasses / Pydantic models representing
the core business entities. They are intentionally decoupled from
any ORM or persistence layer — SQLAlchemy models live in storage/.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


def _new_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class TenantStatus(str, Enum):
    ACTIVE = "active"
    SUSPENDED = "suspended"
    DELETED = "deleted"


class DocumentStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


class SourceType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    HTML = "html"
    API = "api"


class UserRole(str, Enum):
    """RBAC roles defined in TSD Section 10."""
    ADMIN = "admin"
    MANAGER = "manager"
    USER = "user"
    VIEWER = "viewer"


# ---------------------------------------------------------------------------
# Core domain entities
# ---------------------------------------------------------------------------


class Tenant(BaseModel):
    """
    Top-level isolation unit.

    Every resource in the system belongs to a tenant.
    """

    tenant_id: str = Field(default_factory=_new_id)
    name: str
    status: TenantStatus = TenantStatus.ACTIVE
    created_at: datetime = Field(default_factory=_utcnow)

    model_config = {"frozen": True}


class Workspace(BaseModel):
    """
    A logical namespace within a tenant (e.g. a project or department).

    Workspaces provide the second layer of isolation for documents and
    retrieval sessions.
    """

    workspace_id: str = Field(default_factory=_new_id)
    tenant_id: str
    name: str

    model_config = {"frozen": True}


class Document(BaseModel):
    """
    Represents an ingested source document.

    The 'checksum' field is used to detect duplicate uploads and
    to invalidate stale embeddings when a document is re-uploaded.
    """

    document_id: str = Field(default_factory=_new_id)
    workspace_id: str
    title: str
    source_type: SourceType
    version: int = 1
    status: DocumentStatus = DocumentStatus.PENDING
    checksum: Optional[str] = None
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)

    # Mandatory metadata fields (TSD Section 7)
    tenant_id: str
    tags: list[str] = Field(default_factory=list)

    model_config = {"frozen": False}


class Chunk(BaseModel):
    """
    A text segment produced by the chunking layer.

    Chunks are the atomic units stored and searched in the vector DB.
    """

    chunk_id: str = Field(default_factory=_new_id)
    document_id: str
    content: str
    chunk_index: int
    token_count: int

    # Propagated for filtering without joins
    workspace_id: str
    tenant_id: str

    model_config = {"frozen": True}


class Embedding(BaseModel):
    """
    A dense vector representation of a Chunk.

    Storing 'model_name' allows safe re-embedding if the model changes.
    """

    embedding_id: str = Field(default_factory=_new_id)
    chunk_id: str
    vector: list[float]
    model_name: str
    created_at: datetime = Field(default_factory=_utcnow)

    model_config = {"frozen": True}


class RetrievalSession(BaseModel):
    """
    A record of a single retrieval operation.

    Used for logging, evaluation (RAGAS), and feedback association.
    """

    session_id: str = Field(default_factory=_new_id)
    query: str
    retrieved_chunks: list[str]  # list of chunk_ids
    scores: list[float]
    workspace_id: str
    tenant_id: str
    created_at: datetime = Field(default_factory=_utcnow)

    model_config = {"frozen": True}


class Feedback(BaseModel):
    """
    User feedback on a generated response.

    'rating' is a simple thumbs-up/down signal; 'comment' is free-form.
    """

    feedback_id: str = Field(default_factory=_new_id)
    session_id: str
    rating: int = Field(ge=-1, le=1, description="-1=negative, 0=neutral, 1=positive")
    comment: Optional[str] = None
    created_at: datetime = Field(default_factory=_utcnow)

    model_config = {"frozen": True}


# ---------------------------------------------------------------------------
# Value objects (not persisted directly)
# ---------------------------------------------------------------------------


class RetrievedContext(BaseModel):
    """
    Assembled context passed to the LLM generation layer.

    Produced by context_assembler.py after retrieval + reranking.
    """

    chunks: list[Chunk]
    scores: list[float]
    sources: list[str]  # document titles / IDs for citation
    token_budget_used: int

    model_config = {"frozen": True}


class GenerationResult(BaseModel):
    """
    Final output from the LLM provider, returned via the Chat API.
    """

    answer: str
    session_id: str
    sources: list[str]
    tokens_used: int
    latency_ms: float
    metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = {"frozen": True}
