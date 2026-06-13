"""
Jina Embedder — پیاده‌سازی IEmbedder با Jina AI API

مزایای Jina نسبت به OpenAI:
  - پشتیبانی بومی از متون طولانی (تا 8192 توکن)
  - مدل‌های چندزبانه با کیفیت بالا برای فارسی
  - هزینه پایین‌تر به ازای توکن

مدل‌های پشتیبانی‌شده:
  - jina-embeddings-v3       (1024 dim، چندزبانه، پیش‌فرض)
  - jina-embeddings-v2-base-en  (768 dim، انگلیسی)
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from core.interfaces.i_embedder import IEmbedder
from core.models.domain import Chunk, Embedding

logger = logging.getLogger(__name__)

_JINA_API_URL = "https://api.jina.ai/v1/embeddings"
_MAX_BATCH_SIZE = 128
_MAX_RETRIES = 3
_RETRY_DELAY = 1.0


class JinaEmbedder(IEmbedder):
    """
    Embedder با Jina AI Embeddings API.

    از httpx برای async HTTP requests استفاده می‌کند.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "jina-embeddings-v3",
        dimensions: int = 1024,
        batch_size: int = 64,
        task: str = "retrieval.passage",
    ) -> None:
        """
        Args:
            api_key:    کلید Jina AI API
            model:      نام مدل
            dimensions: ابعاد خروجی
            batch_size: تعداد chunk در هر batch
            task:       نوع task — 'retrieval.passage' برای indexing
                        'retrieval.query' برای embed_query
        """
        self._api_key = api_key
        self._model = model
        self._dimensions = dimensions
        self._batch_size = min(batch_size, _MAX_BATCH_SIZE)
        self._passage_task = task
        self._client = None

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, chunks: list[Chunk]) -> list[Embedding]:
        """Chunk‌ها را با task=retrieval.passage embed می‌کند."""
        if not chunks:
            return []

        client = self._get_client()
        embeddings: list[Embedding] = []

        for batch_start in range(0, len(chunks), self._batch_size):
            batch = chunks[batch_start: batch_start + self._batch_size]
            batch_embs = await self._embed_batch(
                client, batch, task="retrieval.passage"
            )
            embeddings.extend(batch_embs)

        return embeddings

    async def embed_query(self, query: str) -> list[float]:
        """Query را با task=retrieval.query embed می‌کند."""
        if not query.strip():
            raise ValueError("query نمی‌تواند خالی باشد")

        client = self._get_client()

        for attempt in range(_MAX_RETRIES):
            try:
                response = await client.post(
                    _JINA_API_URL,
                    json={
                        "model": self._model,
                        "input": [query],
                        "task": "retrieval.query",
                    },
                )
                response.raise_for_status()
                data = response.json()
                return data["data"][0]["embedding"]

            except Exception as e:
                if attempt < _MAX_RETRIES - 1:
                    await asyncio.sleep(_RETRY_DELAY * (2 ** attempt))
                else:
                    raise RuntimeError(f"خطا در Jina embed_query: {e}") from e

        raise RuntimeError("تلاش مجدد Jina embed_query ناموفق بود")

    def _get_client(self):
        """Lazy initialization کلاینت httpx async."""
        if self._client is None:
            try:
                import httpx
            except ImportError:
                raise ImportError("httpx نصب نیست:\npip install httpx")
            self._client = httpx.AsyncClient(
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                timeout=60.0,
            )
        return self._client

    async def _embed_batch(
        self, client, batch: list[Chunk], task: str
    ) -> list[Embedding]:
        """یک batch از chunk‌ها را embed می‌کند."""
        texts = [chunk.content for chunk in batch]

        for attempt in range(_MAX_RETRIES):
            try:
                response = await client.post(
                    _JINA_API_URL,
                    json={
                        "model": self._model,
                        "input": texts,
                        "task": task,
                    },
                )
                response.raise_for_status()
                data = response.json()

                return [
                    Embedding(
                        chunk_id=chunk.chunk_id,
                        vector=item["embedding"],
                        model_name=self._model,
                    )
                    for chunk, item in zip(batch, data["data"])
                ]

            except Exception as e:
                if attempt < _MAX_RETRIES - 1:
                    await asyncio.sleep(_RETRY_DELAY * (2 ** attempt))
                else:
                    raise RuntimeError(
                        f"خطا در Jina embed batch: {e}"
                    ) from e

        raise RuntimeError("batch embedding Jina ناموفق بود")
