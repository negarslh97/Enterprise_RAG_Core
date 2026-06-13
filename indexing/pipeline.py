"""
Indexing Pipeline — ارکستراسیون Chunking + Embedding + Vector Storage

این pipeline جایی است که فاز ۳ (ingestion) به فاز ۴ (indexing) وصل می‌شود.
توسط IngestionPipeline پس از پاکسازی متن فراخوانی می‌شود.

جریان کامل:
  cleaned_text
      │
      ▼
  IChunker.chunk()          ← Strategy Pattern (recursive / semantic)
      │  لیست Chunk
      ▼
  IEmbedder.embed()         ← Provider Agnostic (OpenAI / Jina / Local)
      │  لیست Embedding
      ▼
  ChunkRepository.bulk_create()
  VectorRepository.bulk_upsert()
      │
      ▼
  DocumentRepository.update_status(INDEXED)
      │
      ▼
  emit IndexUpdated event

خطامدیری:
  - اگر embedding ناموفق باشد → status=FAILED، chunk‌ها rollback
  - chunk‌های جزئی هرگز بدون embedding ذخیره نمی‌شوند (atomic)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from core.events.catalog import EmbeddingCreated, IndexUpdated
from core.interfaces.i_chunker import IChunker
from core.interfaces.i_embedder import IEmbedder
from core.models.domain import Chunk, Document, DocumentStatus, Embedding
from storage.repositories.chunk_repository import ChunkRepository
from storage.repositories.doc_repository import DocumentRepository
from storage.repositories.vector_repository import VectorRepository

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DTOs
# ---------------------------------------------------------------------------


@dataclass
class IndexingResult:
    """نتیجه indexing یک سند."""

    document_id: str
    chunk_count: int
    embedding_count: int
    status: DocumentStatus
    error: str | None = None


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class IndexingPipeline:
    """
    Pipeline اصلی Chunking + Embedding + Storage.

    Dependency Injection:
      - session:  AsyncSession از FastAPI Depends(get_db)
      - chunker:  IChunker از create_chunker(settings)
      - embedder: IEmbedder از create_embedder(settings)
    """

    def __init__(
        self,
        session: AsyncSession,
        chunker: IChunker,
        embedder: IEmbedder,
    ) -> None:
        self._session = session
        self._chunker = chunker
        self._embedder = embedder
        self._doc_repo = DocumentRepository(session)
        self._chunk_repo = ChunkRepository(session)
        self._vector_repo = VectorRepository(session)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def index_document(
        self,
        document: Document,
        cleaned_text: str,
    ) -> IndexingResult:
        """
        یک سند پاکسازی‌شده را کامل index می‌کند.

        این متد atomic است:
          اگر embedding ناموفق باشد، chunk‌های ذخیره‌شده نیز rollback می‌شوند
          (هر دو در یک session/transaction هستند).

        Args:
            document:     Document با status=PROCESSING
            cleaned_text: متن پاکسازی‌شده از ingestion pipeline

        Returns:
            IndexingResult با تعداد chunk و embedding
        """
        logger.info(
            "شروع indexing سند",
            extra={
                "document_id": document.document_id,
                "text_length": len(cleaned_text),
                "chunker": self._chunker.strategy_name,
            },
        )

        try:
            # ─── Step 1: Chunking ────────────────────────────────────────
            chunks = self._run_chunking(document, cleaned_text)

            if not chunks:
                logger.warning(
                    "هیچ chunk‌ای از سند استخراج نشد",
                    extra={"document_id": document.document_id},
                )
                await self._doc_repo.update_status(
                    document.document_id,
                    document.tenant_id,
                    DocumentStatus.FAILED,
                )
                return IndexingResult(
                    document_id=document.document_id,
                    chunk_count=0,
                    embedding_count=0,
                    status=DocumentStatus.FAILED,
                    error="chunking هیچ chunk‌ای تولید نکرد",
                )

            # ─── Step 2: ذخیره Chunk‌ها در DB ───────────────────────────
            saved_chunks = await self._chunk_repo.bulk_create(chunks)
            logger.info(
                "Chunk‌ها ذخیره شدند",
                extra={
                    "document_id": document.document_id,
                    "chunk_count": len(saved_chunks),
                },
            )

            # ─── Step 3: Embedding ──────────────────────────────────────
            embeddings = await self._run_embedding(saved_chunks)

            # ─── Step 4: ذخیره Embedding‌ها در Vector DB ─────────────────
            await self._vector_repo.bulk_upsert(embeddings)
            logger.info(
                "Embedding‌ها ذخیره شدند",
                extra={
                    "document_id": document.document_id,
                    "embedding_count": len(embeddings),
                    "model": self._embedder.model_name,
                },
            )

            # ─── Step 5: به‌روزرسانی status → INDEXED ────────────────────
            await self._doc_repo.update_status(
                document.document_id,
                document.tenant_id,
                DocumentStatus.INDEXED,
            )

            # ─── Step 6: Emit events ─────────────────────────────────────
            _emit_event(
                EmbeddingCreated(
                    document_id=document.document_id,
                    workspace_id=document.workspace_id,
                    tenant_id=document.tenant_id,
                    embedding_count=len(embeddings),
                    model_name=self._embedder.model_name,
                )
            )
            _emit_event(
                IndexUpdated(
                    document_id=document.document_id,
                    workspace_id=document.workspace_id,
                    tenant_id=document.tenant_id,
                )
            )

            logger.info(
                "Indexing کامل شد",
                extra={
                    "document_id": document.document_id,
                    "chunk_count": len(saved_chunks),
                    "embedding_count": len(embeddings),
                },
            )

            return IndexingResult(
                document_id=document.document_id,
                chunk_count=len(saved_chunks),
                embedding_count=len(embeddings),
                status=DocumentStatus.INDEXED,
            )

        except Exception as e:
            logger.exception(
                "خطا در indexing pipeline",
                extra={
                    "document_id": document.document_id,
                    "error": str(e),
                },
            )
            # تلاش برای به‌روزرسانی status به FAILED
            try:
                await self._doc_repo.update_status(
                    document.document_id,
                    document.tenant_id,
                    DocumentStatus.FAILED,
                )
            except Exception as update_err:
                logger.error(
                    "نمی‌توان status را به FAILED تغییر داد",
                    extra={"error": str(update_err)},
                )
            raise

    async def reindex_document(
        self,
        document: Document,
        cleaned_text: str,
    ) -> IndexingResult:
        """
        یک سند قبلاً indexed را دوباره index می‌کند.

        chunk‌ها و embedding‌های قدیمی را حذف کرده و از نو می‌سازد.
        مفید برای:
          - تغییر مدل embedding
          - تغییر استراتژی chunking
          - آپلود نسخه جدید سند

        Args:
            document:     Document با هر status
            cleaned_text: متن جدید

        Returns:
            IndexingResult
        """
        logger.info(
            "شروع re-indexing سند",
            extra={"document_id": document.document_id},
        )

        # حذف chunk‌ها و embedding‌های قدیمی
        deleted_chunks = await self._chunk_repo.delete_by_document(
            document.document_id, document.tenant_id
        )
        logger.info(
            "Chunk‌های قدیمی حذف شدند",
            extra={
                "document_id": document.document_id,
                "deleted_count": deleted_chunks,
            },
        )

        # status را به PROCESSING برمی‌گردانیم
        await self._doc_repo.update_status(
            document.document_id,
            document.tenant_id,
            DocumentStatus.PROCESSING,
        )

        # index مجدد
        return await self.index_document(document, cleaned_text)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _run_chunking(
        self, document: Document, text: str
    ) -> list[Chunk]:
        """
        متن را با IChunker تقطیع می‌کند.

        synchronous است چون IChunker.chunk() sync است.
        """
        chunks = self._chunker.chunk(
            text=text,
            document_id=document.document_id,
            workspace_id=document.workspace_id,
            tenant_id=document.tenant_id,
        )
        logger.debug(
            "Chunking انجام شد",
            extra={
                "document_id": document.document_id,
                "chunk_count": len(chunks),
                "strategy": self._chunker.strategy_name,
            },
        )
        return chunks

    async def _run_embedding(
        self, chunks: list[Chunk]
    ) -> list[Embedding]:
        """
        Chunk‌ها را embed می‌کند.

        async است چون IEmbedder.embed() async است.
        """
        embeddings = await self._embedder.embed(chunks)

        if len(embeddings) != len(chunks):
            raise RuntimeError(
                f"تعداد embedding ({len(embeddings)}) با "
                f"تعداد chunk ({len(chunks)}) برابر نیست"
            )
        return embeddings


# ---------------------------------------------------------------------------
# Event helper
# ---------------------------------------------------------------------------


def _emit_event(event) -> None:
    """در MVP فقط log می‌کند؛ در Phase 3 scale-out به message broker می‌رود."""
    logger.info(
        "Domain event",
        extra={
            "event_type": type(event).__name__,
            "event_id": event.event_id,
        },
    )
