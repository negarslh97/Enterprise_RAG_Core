"""
Cross-Encoder Reranker — پیاده‌سازی IReranker

Cross-encoder برخلاف bi-encoder (که query و chunk را جداگانه embed می‌کند)،
query و chunk را با هم به مدل می‌دهد و یک score رابطه‌ای تولید می‌کند.

این روش دقیق‌تر اما کندتر است — به همین دلیل فقط روی top_k نتایج اعمال می‌شود.

جریان:
  retrieve() → top 20 chunk → rerank() → top 5 chunk

مدل‌های پیشنهادی:
  - cross-encoder/ms-marco-MiniLM-L-6-v2  (سریع، انگلیسی)
  - cross-encoder/ms-marco-MiniLM-L-12-v2 (دقیق‌تر)
  - BAAI/bge-reranker-base                (چندزبانه)
"""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

from core.interfaces.i_reranker import IReranker
from core.models.domain import Chunk

logger = logging.getLogger(__name__)

# thread pool مجزا از embedder برای reranker
_reranker_executor = ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="reranker"
)


class CrossEncoderReranker(IReranker):
    """
    Reranker با مدل cross-encoder از sentence-transformers.

    اگر sentence-transformers موجود نباشد، passthrough می‌کند
    (همان ترتیب ورودی را برمی‌گرداند).
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 32,
    ) -> None:
        """
        Args:
            model_name: نام cross-encoder از sentence-transformers
            batch_size: تعداد (query, chunk) در هر batch
        """
        self._model_name = model_name
        self._batch_size = batch_size
        self._model = None  # lazy load

    # ------------------------------------------------------------------
    # IReranker
    # ------------------------------------------------------------------

    async def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        top_k: int | None = None,
    ) -> list[tuple[Chunk, float]]:
        """
        chunk‌ها را بر اساس ارتباط با query rerank می‌کند.

        Args:
            query:  query کاربر
            chunks: chunk‌های برگشتی از retrieval
            top_k:  تعداد نتایج نهایی (None = همه)

        Returns:
            لیست (Chunk, score) مرتب‌شده نزولی
        """
        if not chunks:
            return []

        if len(chunks) == 1:
            return [(chunks[0], 1.0)]

        try:
            model = self._load_model()
        except ImportError:
            logger.warning(
                "sentence-transformers موجود نیست — reranker passthrough",
                extra={"model": self._model_name},
            )
            # passthrough: همان ترتیب با score‌های یکنواخت
            result = [(chunk, 1.0 - i * 0.01) for i, chunk in enumerate(chunks)]
            return result[:top_k] if top_k else result

        # اجرا در thread pool چون cross-encoder synchronous است
        loop = asyncio.get_event_loop()
        scored = await loop.run_in_executor(
            _reranker_executor,
            self._score_sync,
            model,
            query,
            chunks,
        )

        # مرتب‌سازی نزولی بر اساس score
        scored.sort(key=lambda x: x[1], reverse=True)

        logger.debug(
            "Reranking کامل شد",
            extra={
                "input_count": len(chunks),
                "output_count": len(scored[:top_k] if top_k else scored),
                "model": self._model_name,
            },
        )

        return scored[:top_k] if top_k else scored

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _load_model(self):
        """Lazy load cross-encoder model."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError:
                raise ImportError(
                    "sentence-transformers نصب نیست:\n"
                    "pip install sentence-transformers"
                )
            logger.info(
                "بارگذاری Cross-Encoder reranker",
                extra={"model": self._model_name},
            )
            self._model = CrossEncoder(self._model_name)
        return self._model

    def _score_sync(
        self,
        model,
        query: str,
        chunks: list[Chunk],
    ) -> list[tuple[Chunk, float]]:
        """Scoring synchronous — در thread pool اجرا می‌شود."""
        pairs = [[query, chunk.content] for chunk in chunks]

        # batch scoring
        scores = model.predict(
            pairs,
            batch_size=self._batch_size,
            show_progress_bar=False,
        )

        return [
            (chunk, float(score))
            for chunk, score in zip(chunks, scores)
        ]


class PassthroughReranker(IReranker):
    """
    Reranker خالی — همان ترتیب retrieval را برمی‌گرداند.

    وقتی reranker_enabled=False در settings است استفاده می‌شود.
    این pattern از if/else در retrieval engine جلوگیری می‌کند.
    """

    async def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        top_k: int | None = None,
    ) -> list[tuple[Chunk, float]]:
        """همان ترتیب ورودی با score یکنواخت."""
        result = [
            (chunk, 1.0 - i * 0.001)
            for i, chunk in enumerate(chunks)
        ]
        return result[:top_k] if top_k else result
