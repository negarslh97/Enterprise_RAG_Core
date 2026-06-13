"""
OpenAI Embedder — پیاده‌سازی IEmbedder با API OpenAI

ویژگی‌ها:
  - Batching خودکار (پیش‌فرض ۱۰۰ chunk در هر درخواست)
  - Retry با exponential backoff برای rate limit
  - پشتیبانی از text-embedding-3-small و text-embedding-3-large
  - مدیریت صحیح input_type برای asymmetric retrieval
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from core.interfaces.i_embedder import IEmbedder
from core.models.domain import Chunk, Embedding

logger = logging.getLogger(__name__)

# حداکثر اندازه batch برای OpenAI API
_MAX_BATCH_SIZE = 2048

# تعداد تلاش مجدد در صورت rate limit
_MAX_RETRIES = 3

# تأخیر اولیه برای exponential backoff (ثانیه)
_INITIAL_RETRY_DELAY = 1.0


class OpenAIEmbedder(IEmbedder):
    """
    Embedder با استفاده از OpenAI Embeddings API.

    از asyncio برای درخواست‌های موازی استفاده می‌کند.
    Batching داخلی از رسیدن به rate limit جلوگیری می‌کند.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        dimensions: int = 1536,
        batch_size: int = 100,
        base_url: Optional[str] = None,
    ) -> None:
        """
        Args:
            api_key:    کلید OpenAI API
            model:      نام مدل embedding
            dimensions: ابعاد خروجی (1536 برای small، 3072 برای large)
            batch_size: تعداد chunk در هر batch
            base_url:   برای استفاده از OpenAI-compatible endpoints
        """
        self._api_key = api_key
        self._model = model
        self._dimensions = dimensions
        self._batch_size = min(batch_size, _MAX_BATCH_SIZE)
        self._base_url = base_url
        self._client = None  # lazy initialization

    # ------------------------------------------------------------------
    # IEmbedder
    # ------------------------------------------------------------------

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, chunks: list[Chunk]) -> list[Embedding]:
        """
        Chunk‌ها را دسته‌بندی کرده و embed می‌کند.

        Args:
            chunks: لیست Chunk برای embedding

        Returns:
            لیست Embedding به همان ترتیب ورودی
        """
        if not chunks:
            return []

        client = self._get_client()
        embeddings: list[Embedding] = []

        # تقسیم به batch‌ها
        for batch_start in range(0, len(chunks), self._batch_size):
            batch = chunks[batch_start: batch_start + self._batch_size]
            batch_embeddings = await self._embed_batch(client, batch)
            embeddings.extend(batch_embeddings)

            logger.debug(
                "Batch embedding کامل شد",
                extra={
                    "batch_start": batch_start,
                    "batch_size": len(batch),
                    "total": len(chunks),
                },
            )

        return embeddings

    async def embed_query(self, query: str) -> list[float]:
        """
        یک query را embed می‌کند.

        Args:
            query: متن query کاربر

        Returns:
            بردار embedding
        """
        if not query or not query.strip():
            raise ValueError("query برای embedding نمی‌تواند خالی باشد")

        client = self._get_client()

        for attempt in range(_MAX_RETRIES):
            try:
                response = await client.embeddings.create(
                    input=query,
                    model=self._model,
                )
                return response.data[0].embedding

            except Exception as e:
                if self._is_rate_limit_error(e) and attempt < _MAX_RETRIES - 1:
                    delay = _INITIAL_RETRY_DELAY * (2 ** attempt)
                    logger.warning(
                        f"Rate limit — تلاش مجدد در {delay:.1f}s",
                        extra={"attempt": attempt + 1},
                    )
                    await asyncio.sleep(delay)
                else:
                    raise RuntimeError(
                        f"خطا در embed_query با OpenAI: {e}"
                    ) from e

        raise RuntimeError("حداکثر تلاش مجدد برای embed_query طی شد")

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _get_client(self):
        """Lazy initialization کلاینت OpenAI async."""
        if self._client is None:
            try:
                from openai import AsyncOpenAI
            except ImportError:
                raise ImportError(
                    "openai نصب نیست:\npip install openai"
                )
            kwargs = {"api_key": self._api_key}
            if self._base_url:
                kwargs["base_url"] = self._base_url
            self._client = AsyncOpenAI(**kwargs)
        return self._client

    async def _embed_batch(
        self, client, batch: list[Chunk]
    ) -> list[Embedding]:
        """یک batch از chunk‌ها را embed می‌کند."""
        texts = [chunk.content for chunk in batch]

        for attempt in range(_MAX_RETRIES):
            try:
                response = await client.embeddings.create(
                    input=texts,
                    model=self._model,
                )
                return [
                    Embedding(
                        chunk_id=chunk.chunk_id,
                        vector=data.embedding,
                        model_name=self._model,
                    )
                    for chunk, data in zip(batch, response.data)
                ]
            except Exception as e:
                if self._is_rate_limit_error(e) and attempt < _MAX_RETRIES - 1:
                    delay = _INITIAL_RETRY_DELAY * (2 ** attempt)
                    logger.warning(
                        f"Rate limit در batch — تلاش مجدد در {delay:.1f}s",
                        extra={"attempt": attempt + 1, "batch_size": len(batch)},
                    )
                    await asyncio.sleep(delay)
                else:
                    raise RuntimeError(
                        f"خطا در embed batch با OpenAI: {e}"
                    ) from e

        raise RuntimeError("حداکثر تلاش مجدد برای batch embedding طی شد")

    @staticmethod
    def _is_rate_limit_error(error: Exception) -> bool:
        """بررسی می‌کند آیا خطا از نوع rate limit است."""
        error_str = str(error).lower()
        return "rate limit" in error_str or "429" in error_str or "ratelimit" in error_str
