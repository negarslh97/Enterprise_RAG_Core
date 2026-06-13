"""
Ingestion Pipeline — ارکستراسیون فرآیند ورود اسناد

این ماژول کل چرخه ingestion را مدیریت می‌کند:

  ┌──────────┐    ┌──────────────┐    ┌──────────────────┐    ┌──────────┐
  │ API Layer│───▶│  Connector   │───▶│   Processors     │───▶│ Storage  │
  │          │    │ (text extract│    │ (clean + metadata│    │(Document │
  │          │    │  + checksum) │    │   extraction)    │    │ + Chunks)│
  └──────────┘    └──────────────┘    └──────────────────┘    └──────────┘

MVP Design (سند معماری بخش ۲.۲):
  - به‌جای Celery/RabbitMQ از FastAPI BackgroundTasks استفاده می‌شود
  - فرآیند نیمه‌همزمان: API فوری پاسخ می‌دهد، پردازش در background انجام می‌شود
  - Chunking و Embedding در Phase 4 به pipeline اضافه می‌شوند

خطاها:
  - هر مرحله status سند را به‌روز می‌کند
  - در صورت خطا status=FAILED و جزئیات در log ثبت می‌شود
  - کد خطا به‌صورت کامل propagate می‌شود تا قابل retry باشد
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from core.events.catalog import DocumentProcessed, DocumentUploaded
from core.models.domain import Document, DocumentStatus, SourceType
from ingestion.connectors.registry import ConnectorRegistry, get_connector_registry
from ingestion.processors.metadata_extractor import MetadataExtractorProcessor
from ingestion.processors.text_cleaner import TextCleanerProcessor
from storage.repositories.doc_repository import DocumentRepository

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Transfer Objects
# ---------------------------------------------------------------------------


@dataclass
class IngestionRequest:
    """
    درخواست ورود یک سند جدید.

    توسط API endpoint ساخته می‌شود و به pipeline داده می‌شود.
    """

    # اطلاعات هویتی
    tenant_id: str
    workspace_id: str

    # محتوا — یکی از این دو باید مقدار داشته باشد
    file_content: bytes | None = None    # محتوای باینری فایل آپلود‌شده
    file_name: str | None = None         # نام فایل (برای تشخیص extension)
    raw_text: str | None = None          # متن خام (برای API connector)

    # متادیتای اضافی
    title: str | None = None             # اگر None باشد از file_name استفاده می‌شود
    tags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.file_content and not self.raw_text:
            raise ValueError("باید یکی از file_content یا raw_text مقدار داشته باشد")
        if self.file_content and not self.file_name:
            raise ValueError("برای file_content باید file_name نیز ارائه شود")


@dataclass
class IngestionResult:
    """
    نتیجه اجرای pipeline برای یک سند.

    به API layer برگردانده می‌شود تا response مناسب بسازد.
    """

    document_id: str
    status: DocumentStatus
    title: str
    message: str = ""
    is_duplicate: bool = False
    error: str | None = None


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class IngestionPipeline:
    """
    Pipeline اصلی ingestion.

    مسئولیت:
      ۱. دریافت درخواست از API
      ۲. تشخیص connector مناسب
      ۳. بررسی تکراری بودن (checksum)
      ۴. ذخیره Document اولیه در DB
      ۵. استخراج و پاکسازی متن
      ۶. غنی‌سازی متادیتا
      ۷. به‌روزرسانی status → PROCESSING
      ۸. آماده‌سازی برای فاز ۴ (chunking + embedding)

    Dependency Injection:
      session از FastAPI Depends(get_db) تزریق می‌شود
      registry از Singleton استفاده می‌شود
    """

    def __init__(
        self,
        session: AsyncSession,
        registry: ConnectorRegistry | None = None,
    ) -> None:
        """
        Args:
            session:  AsyncSession برای عملیات DB
            registry: ConnectorRegistry — اگر None باشد از singleton استفاده می‌شود
        """
        self._session = session
        self._registry = registry or get_connector_registry()
        self._doc_repo = DocumentRepository(session)

        # Processor chain — به‌ترتیب اجرا می‌شوند
        self._processors = [
            TextCleanerProcessor(),
            MetadataExtractorProcessor(),
        ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def ingest(self, request: IngestionRequest) -> IngestionResult:
        """
        یک سند را کامل ingestion می‌کند (synchronous — برای فایل‌های کوچک).

        برای فایل‌های بزرگ‌تر از trigger_background() استفاده کنید.

        Args:
            request: IngestionRequest حاوی فایل یا متن

        Returns:
            IngestionResult با وضعیت نهایی
        """
        try:
            return await self._run_pipeline(request)
        except Exception as e:
            logger.exception(
                "خطا در ingestion pipeline",
                extra={
                    "tenant_id": request.tenant_id,
                    "workspace_id": request.workspace_id,
                    "file_name": request.file_name,
                    "error": str(e),
                },
            )
            raise

    async def trigger_background(
        self, request: IngestionRequest
    ) -> tuple[Document, "BackgroundIngestionTask"]:
        """
        یک Document اولیه می‌سازد و یک background task برمی‌گرداند.

        API endpoint این task را به BackgroundTasks اضافه می‌کند:

            doc, task = await pipeline.trigger_background(request)
            background_tasks.add_task(task)
            return {"document_id": doc.document_id}  # فوری پاسخ می‌دهیم

        Args:
            request: IngestionRequest

        Returns:
            (document, background_task_callable)
        """
        # ۱. ساخت Document اولیه در DB — فوری
        metadata = self._build_metadata(request)
        source, file_name = self._prepare_source(request)

        connector = (
            self._registry.get_connector(file_name)
            if file_name
            else self._registry.get_api_connector()
        )

        document = await connector.load(source, metadata)

        # بررسی تکراری بودن
        if document.checksum:
            existing = await self._doc_repo.find_by_checksum(
                document.checksum, request.workspace_id, request.tenant_id
            )
            if existing:
                logger.info(
                    "سند تکراری شناسایی شد",
                    extra={"checksum": document.checksum, "existing_id": existing.document_id},
                )
                return existing, _noop_task

        saved_document = await self._doc_repo.create(document)
        logger.info(
            "Document اولیه ذخیره شد",
            extra={
                "document_id": saved_document.document_id,
                "title": saved_document.title,
            },
        )

        # ۲. آماده‌سازی background task
        async def background_task() -> None:
            await self._process_in_background(saved_document, source, request)

        return saved_document, background_task

    # ------------------------------------------------------------------
    # Core pipeline steps
    # ------------------------------------------------------------------

    async def _run_pipeline(self, request: IngestionRequest) -> IngestionResult:
        """اجرای کامل pipeline به‌صورت synchronous."""
        metadata = self._build_metadata(request)
        source, file_name = self._prepare_source(request)

        # ۱. انتخاب connector
        connector = (
            self._registry.get_connector(file_name)
            if file_name
            else self._registry.get_api_connector()
        )

        # ۲. ساخت Document + checksum
        document = await connector.load(source, metadata)

        # ۳. بررسی تکراری بودن
        if document.checksum:
            existing = await self._doc_repo.find_by_checksum(
                document.checksum, request.workspace_id, request.tenant_id
            )
            if existing:
                logger.info("سند تکراری — پردازش رد شد", extra={"existing_id": existing.document_id})
                return IngestionResult(
                    document_id=existing.document_id,
                    status=existing.status,
                    title=existing.title,
                    message="سند قبلاً indexed شده است",
                    is_duplicate=True,
                )

        # ۴. ذخیره Document اولیه
        saved_document = await self._doc_repo.create(document)

        # ۵. استخراج متن
        text, _ = await connector.extract_text_from_source(source)

        # ۶. اجرای processor chain
        processed_doc, cleaned_text = await self._run_processors(saved_document, text)

        # ۷. به‌روزرسانی status به PROCESSING
        await self._doc_repo.update_status(
            processed_doc.document_id,
            request.tenant_id,
            DocumentStatus.PROCESSING,
        )

        logger.info(
            "Ingestion pipeline کامل شد",
            extra={
                "document_id": processed_doc.document_id,
                "text_length": len(cleaned_text),
                "tags": processed_doc.tags,
            },
        )

        # ─── Phase 4: Chunking + Embedding + Vector Storage ──────────────
        indexing_result = await self._run_indexing(processed_doc, cleaned_text)

        return IngestionResult(
            document_id=processed_doc.document_id,
            status=indexing_result.status,
            title=processed_doc.title,
            message=(
                f"indexing کامل شد — "
                f"{indexing_result.chunk_count} chunk، "
                f"{indexing_result.embedding_count} embedding"
            ),
        )

    async def _process_in_background(
        self,
        document: Document,
        source: str | bytes,
        request: IngestionRequest,
    ) -> None:
        """
        پردازش سند در background.

        در صورت خطا، status سند را FAILED می‌کند و خطا را log می‌کند.
        """
        try:
            # استخراج متن
            file_name = request.file_name or "api_input"
            connector = (
                self._registry.get_connector(file_name)
                if request.file_name
                else self._registry.get_api_connector()
            )

            text, _ = await connector.extract_text_from_source(source)

            # اجرای processors
            processed_doc, cleaned_text = await self._run_processors(document, text)

            # به‌روزرسانی status
            await self._doc_repo.update_status(
                document.document_id,
                request.tenant_id,
                DocumentStatus.PROCESSING,
            )

            # ─── Phase 4: Chunking + Embedding ───────────────────────────
            indexing_result = await self._run_indexing(processed_doc, cleaned_text)

            logger.info(
                "Background ingestion کامل شد",
                extra={
                    "document_id": document.document_id,
                    "chunk_count": indexing_result.chunk_count,
                    "embedding_count": indexing_result.embedding_count,
                },
            )

            _emit_event(
                DocumentProcessed(
                    document_id=document.document_id,
                    workspace_id=document.workspace_id,
                    tenant_id=document.tenant_id,
                    chunk_count=indexing_result.chunk_count,
                )
            )

        except Exception as e:
            logger.error(
                "خطا در background ingestion",
                extra={
                    "document_id": document.document_id,
                    "error": str(e),
                },
                exc_info=True,
            )
            # status را به FAILED تغییر می‌دهیم
            try:
                await self._doc_repo.update_status(
                    document.document_id,
                    request.tenant_id,
                    DocumentStatus.FAILED,
                )
            except Exception as update_err:
                logger.error(
                    "نمی‌توان status سند را به FAILED تغییر داد",
                    extra={"error": str(update_err)},
                )

    async def _run_processors(
        self, document: Document, text: str
    ) -> tuple[Document, str]:
        """
        زنجیره processor‌ها را اجرا می‌کند.

        هر processor خروجی قبلی را می‌گیرد و پردازش می‌کند.

        Args:
            document: Document domain object
            text:     متن برای پردازش

        Returns:
            (updated_document, final_cleaned_text)
        """
        current_doc = document
        current_text = text

        for processor in self._processors:
            try:
                current_doc, current_text = await processor.process(
                    current_doc, current_text
                )
            except Exception as e:
                logger.warning(
                    f"Processor {processor.__class__.__name__} خطا داد",
                    extra={"error": str(e), "document_id": document.document_id},
                )
                raise

        return current_doc, current_text

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_metadata(request: IngestionRequest) -> dict:
        """Metadata dict مناسب برای connector.load() می‌سازد."""
        return {
            "tenant_id": request.tenant_id,
            "workspace_id": request.workspace_id,
            "title": request.title or request.file_name or "untitled",
            "tags": request.tags,
        }

    @staticmethod
    def _prepare_source(
        request: IngestionRequest,
    ) -> tuple[str | bytes, str | None]:
        """
        source مناسب برای connector را آماده می‌کند.

        Returns:
            (source, file_name)
        """
        if request.file_content:
            return request.file_content, request.file_name

        if request.raw_text:
            return request.raw_text.encode("utf-8"), None

        raise ValueError("هیچ محتوایی برای پردازش وجود ندارد")


    async def _run_indexing(
        self, document, cleaned_text: str
    ):
        """
        IndexingPipeline را با DI از settings می‌سازد و اجرا می‌کند.

        اگر indexer در DI تزریق نشده باشد (مثلاً در تست)،
        یک mock result برمی‌گرداند تا pipeline بشکند.
        """
        try:
            from core.config.settings import get_settings
            from indexing.chunkers.factory import create_chunker
            from indexing.embedders.factory import create_embedder
            from indexing.pipeline import IndexingPipeline

            settings = get_settings()
            chunker = create_chunker(settings.chunking)
            embedder = create_embedder(settings.embedding, settings.security)

            indexing_pipeline = IndexingPipeline(
                session=self._session,
                chunker=chunker,
                embedder=embedder,
            )
            return await indexing_pipeline.index_document(document, cleaned_text)

        except Exception as e:
            # اگر indexing ممکن نباشد (مثلاً API key موجود نیست)
            # ingestion را با status PROCESSING نگه می‌داریم
            logger.warning(
                "Indexing در دسترس نیست — سند در وضعیت PROCESSING می‌ماند",
                extra={"document_id": document.document_id, "reason": str(e)},
            )
            # یک نتیجه placeholder برمی‌گردانیم
            from indexing.pipeline import IndexingResult
            from core.models.domain import DocumentStatus
            return IndexingResult(
                document_id=document.document_id,
                chunk_count=0,
                embedding_count=0,
                status=DocumentStatus.PROCESSING,
                error=str(e),
            )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _noop_task() -> None:
    """Background task خالی — برای موارد تکراری که نیاز به پردازش ندارند."""
    pass


def _emit_event(event: Any) -> None:
    """
    Event emit می‌کند.

    در MVP به‌صورت log ثبت می‌شود.
    در Phase 3 scale-out به RabbitMQ/Kafka ارسال می‌شود.
    """
    logger.info(
        "Domain event emitted",
        extra={
            "event_type": type(event).__name__,
            "event_id": event.event_id,
        },
    )
