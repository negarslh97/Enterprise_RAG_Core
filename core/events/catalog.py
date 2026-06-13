"""
Event Catalog (TSD Section 6)

Typed event objects for the internal event bus.

In the MVP phase these events are dispatched in-process via FastAPI
Background Tasks. In Phase 3 (scale-out) they will be published to
RabbitMQ or Kafka with no changes to the event schema.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


def _new_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Base event
# ---------------------------------------------------------------------------


class BaseEvent(BaseModel):
    """
    Common envelope for all domain events.

    event_id and occurred_at are assigned automatically.
    """

    event_id: str = Field(default_factory=_new_id)
    occurred_at: datetime = Field(default_factory=_utcnow)
    metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = {"frozen": True}


# ---------------------------------------------------------------------------
# Ingestion events
# ---------------------------------------------------------------------------


class DocumentUploaded(BaseEvent):
    """
    Emitted when a new document has been successfully received by the API.

    Triggers the ingestion pipeline (parsing → chunking → embedding).
    """

    document_id: str
    workspace_id: str
    tenant_id: str
    source_type: str
    file_name: str | None = None


class DocumentProcessed(BaseEvent):
    """
    Emitted when a document has been fully parsed and cleaned,
    and is ready for chunking.
    """

    document_id: str
    workspace_id: str
    tenant_id: str
    chunk_count: int


# ---------------------------------------------------------------------------
# Indexing events
# ---------------------------------------------------------------------------


class EmbeddingCreated(BaseEvent):
    """
    Emitted when all embeddings for a document have been generated
    and are ready to be stored in the vector DB.
    """

    document_id: str
    workspace_id: str
    tenant_id: str
    embedding_count: int
    model_name: str


class IndexUpdated(BaseEvent):
    """
    Emitted when the vector index has been updated with new embeddings.

    Downstream subscribers (e.g. cache invalidation) can use this event
    to refresh pre-computed retrieval results.
    """

    document_id: str
    workspace_id: str
    tenant_id: str


# ---------------------------------------------------------------------------
# Feedback events
# ---------------------------------------------------------------------------


class FeedbackReceived(BaseEvent):
    """
    Emitted when a user submits feedback on a generated response.

    Can be consumed by offline fine-tuning or quality monitoring pipelines.
    """

    feedback_id: str
    session_id: str
    rating: int
    has_comment: bool
