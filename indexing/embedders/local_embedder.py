"""
Local Embedder — پیاده‌سازی IEmbedder با sentence-transformers

مناسب برای:
  - محیط‌های بدون اینترنت (on-premise)
  - پروژه‌های حساس (پزشکی، مالی) که داده نمی‌تواند به cloud برود
  - توسعه و تست بدون هزینه API

مدل‌های پیشنهادی:
  - all-MiniLM-L6-v2     (384 dim, سریع، مناسب عمومی)
  - all-mpnet-base-v2    (768 dim، دقیق‌تر)
  - paraphrase-multilingual-MiniLM-L12-v2  (384 dim، چندزبانه — فارسی)
"""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from core.interfaces.i_embedder import IEmbedder
from core.models.domain import Chunk, Embedding

logger = logging.getLogger(__name__)

# thread pool برای اجرای synchronous model در async context
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="embedder")


class LocalEmbedder(IEmbedder):
    """
    Embedder محلی با sentence-transformers.

    مدل در اولین فراخوانی بارگذاری می‌شود (lazy load)
    تا startup time اپلیکیشن طولانی نشود.

    اجرا در thread pool انجام می‌شود چون sentence-transformers
    synchronous است اما ما در async context هستیم.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 64,
        device: Optional[str] = None,
    ) -> None:
        """
        Args:
            model_name: نام مدل sentence-transformers یا مسیر local
            batch_size: تعداد chunk در هر batch (معمولاً کمتر از OpenAI)
            device:     'cpu', 'cuda', 'mps' — None = تشخیص خودکار
        """
        self._model_name_str = model_name
        self._batch_size = batch_size
        self._device = device
        self._model = None  # lazy load
        self._dims: Optional[int] = None  # از مدل خوانده می‌شود

    # ------------------------------------------------------------------
    # IEmbedder
    # ------------------------------------------------------------------

    @property
    def model_name(self) -> str:
        return self._model_name_str

    @property
    def dimensions(self) -> int:
        if self._dims is None:
            # برای گرفتن dimensions باید مدل بارگذاری شود
            self._load_model()
        return self._dims

    async def embed(self, chunks: list[Chunk]) -> list[Embedding]:
        """
        Chunk‌ها را در thread pool embed می‌کند.

        Args:
            chunks: لیست Chunk

        Returns:
            لیست Embedding به همان ترتیب ورودی
        """
        if not chunks:
            return []

        loop = asyncio.get_event_loop()

        # تقسیم به batch و اجرا در thread pool
        embeddings: list[Embedding] = []
        for batch_start in range(0, len(chunks), self._batch_size):
            batch = chunks[batch_start: batch_start + self._batch_size]
            batch_embeddings = await loop.run_in_executor(
                _executor,
                self._embed_batch_sync,
                batch,
            )
            embeddings.extend(batch_embeddings)

            logger.debug(
                "Local batch embedding کامل شد",
                extra={
                    "batch_start": batch_start,
                    "batch_size": len(batch),
                    "model": self._model_name_str,
                },
            )

        return embeddings

    async def embed_query(self, query: str) -> list[float]:
        """
        Query را در thread pool embed می‌کند.

        Args:
            query: متن query کاربر

        Returns:
            بردار embedding
        """
        if not query or not query.strip():
            raise ValueError("query نمی‌تواند خالی باشد")

        loop = asyncio.get_event_loop()
        vector = await loop.run_in_executor(
            _executor,
            self._encode_single_sync,
            query,
        )
        return vector

    # ------------------------------------------------------------------
    # Sync helpers (اجرا در thread pool)
    # ------------------------------------------------------------------

    def _embed_batch_sync(self, batch: list[Chunk]) -> list[Embedding]:
        """Batch embedding synchronous — در thread pool اجرا می‌شود."""
        model = self._load_model()
        texts = [chunk.content for chunk in batch]

        vectors = model.encode(
            texts,
            batch_size=self._batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,  # cosine similarity بهتر عمل کند
        )

        return [
            Embedding(
                chunk_id=chunk.chunk_id,
                vector=vector.tolist(),
                model_name=self._model_name_str,
            )
            for chunk, vector in zip(batch, vectors)
        ]

    def _encode_single_sync(self, text: str) -> list[float]:
        """تک encode synchronous — در thread pool اجرا می‌شود."""
        model = self._load_model()
        vector = model.encode(
            text,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return vector.tolist()

    def _load_model(self):
        """
        Lazy load مدل sentence-transformers.

        Thread-safe نیست به‌خودی‌خود، اما چون در یک thread pool با
        max_workers=2 اجرا می‌شود و مدل فقط یک بار بارگذاری می‌شود،
        در عمل مشکلی نداریم.
        """
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers نصب نیست:\n"
                "pip install sentence-transformers"
            )

        logger.info(
            "بارگذاری مدل local embedding",
            extra={"model": self._model_name_str, "device": self._device or "auto"},
        )

        kwargs = {}
        if self._device:
            kwargs["device"] = self._device

        self._model = SentenceTransformer(self._model_name_str, **kwargs)

        # ابعاد را از مدل می‌خوانیم
        self._dims = self._model.get_sentence_embedding_dimension()

        logger.info(
            "مدل local embedding بارگذاری شد",
            extra={"model": self._model_name_str, "dimensions": self._dims},
        )
        return self._model
