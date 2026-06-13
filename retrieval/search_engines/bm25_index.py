"""
BM25 Index — موتور جستجوی کلمه‌کلیدی در حافظه

BM25 (Best Match 25) یک الگوریتم رتبه‌بندی مبتنی بر آمار TF-IDF است
که در جستجوی کلمات تخصصی (اصطلاحات پزشکی، اسامی خاص) عملکرد بهتری
از semantic search دارد.

معماری:
  - Index در حافظه نگهداری می‌شود (per workspace)
  - برای warm-up اولیه، تمام chunk‌های workspace بارگذاری می‌شوند
  - Cache با TTL برای جلوگیری از bارگذاری مکرر

کتابخانه: rank-bm25 (pure Python, no C dependency)
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# مدت اعتبار cache ایندکس (ثانیه) — پس از آن rebuild می‌شود
_CACHE_TTL_SECONDS = 300  # 5 دقیقه


def _tokenize(text: str) -> list[str]:
    """
    متن را توکن‌بندی می‌کند.

    برای هر دو متن فارسی و انگلیسی کار می‌کند:
    - حروف کوچک می‌کند (برای انگلیسی)
    - علائم نگارشی را حذف می‌کند
    - روی whitespace جدا می‌کند
    """
    # حذف علائم نگارشی (نه حروف، نه اعداد، نه فضا)
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text, flags=re.UNICODE)
    text = text.lower()
    tokens = text.split()
    # حذف توکن‌های یک‌کاراکتری
    return [t for t in tokens if len(t) > 1]


@dataclass
class BM25Index:
    """
    یک index BM25 برای مجموعه‌ای از chunk‌ها.

    فیلدها:
        chunk_ids:   شناسه‌های chunk به ترتیب corpus
        corpus:      لیست توکن‌های هر chunk
        bm25:        شیء BM25Okapi
        built_at:    زمان ساخت (برای TTL)
    """

    chunk_ids: list[str]
    corpus: list[list[str]]
    bm25: object  # BM25Okapi — type hint با string برای lazy import
    built_at: float = field(default_factory=time.time)

    def is_expired(self, ttl: float = _CACHE_TTL_SECONDS) -> bool:
        return (time.time() - self.built_at) > ttl

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        """
        query را در index جستجو می‌کند.

        Args:
            query: متن جستجو
            top_k: تعداد نتایج

        Returns:
            لیست (chunk_id, score) مرتب‌شده نزولی
        """
        if not self.chunk_ids:
            return []

        tokens = _tokenize(query)
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)

        # زوج‌های (chunk_id, score) را می‌سازیم و مرتب می‌کنیم
        scored = [
            (self.chunk_ids[i], float(scores[i]))
            for i in range(len(self.chunk_ids))
            if scores[i] > 0  # نتایج با score صفر را رد می‌کنیم
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


class BM25IndexManager:
    """
    مدیر index‌های BM25 — یک index به ازای هر workspace.

    مسئولیت:
      - ساخت index برای workspace
      - cache با TTL
      - بارگذاری از repository در صورت نیاز
    """

    def __init__(self) -> None:
        # cache: (workspace_id, tenant_id) → BM25Index
        self._cache: dict[tuple[str, str], BM25Index] = {}

    async def get_index(
        self,
        workspace_id: str,
        tenant_id: str,
        chunk_repo,
    ) -> BM25Index:
        """
        Index BM25 را برای یک workspace برمی‌گرداند (از cache یا rebuild).

        Args:
            workspace_id: شناسه workspace
            tenant_id:    ایزولاسیون tenant
            chunk_repo:   ChunkRepository برای بارگذاری chunk‌ها

        Returns:
            BM25Index آماده برای جستجو
        """
        cache_key = (workspace_id, tenant_id)
        cached = self._cache.get(cache_key)

        if cached and not cached.is_expired():
            return cached

        # rebuild index
        logger.info(
            "BM25 index rebuild",
            extra={"workspace_id": workspace_id},
        )
        index = await self._build_index(workspace_id, tenant_id, chunk_repo)
        self._cache[cache_key] = index
        return index

    def invalidate(self, workspace_id: str, tenant_id: str) -> None:
        """
        Cache یک workspace را منقضی می‌کند.

        پس از اضافه شدن سند جدید فراخوانی می‌شود.
        """
        self._cache.pop((workspace_id, tenant_id), None)

    @staticmethod
    async def _build_index(
        workspace_id: str,
        tenant_id: str,
        chunk_repo,
    ) -> BM25Index:
        """
        Index BM25 را از chunk‌های workspace می‌سازد.

        Args:
            workspace_id: شناسه workspace
            tenant_id:    ایزولاسیون tenant
            chunk_repo:   ChunkRepository

        Returns:
            BM25Index ساخته‌شده

        Raises:
            ImportError: اگر rank-bm25 نصب نباشد
        """
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            raise ImportError(
                "rank-bm25 نصب نیست:\npip install rank-bm25"
            )

        # بارگذاری تمام chunk‌های workspace
        chunks = await chunk_repo.get_all(
            filters={
                "workspace_id": workspace_id,
                "tenant_id": tenant_id,
            },
            limit=50000,  # حد بالا برای MVP
        )

        if not chunks:
            logger.warning(
                "هیچ chunk‌ای برای BM25 index یافت نشد",
                extra={"workspace_id": workspace_id},
            )
            # یک index خالی می‌سازیم
            return BM25Index(
                chunk_ids=[],
                corpus=[],
                bm25=BM25Okapi([["placeholder"]]),
            )

        chunk_ids = [c.id for c in chunks]
        corpus = [_tokenize(c.content) for c in chunks]

        # BM25 نیاز به حداقل یک توکن دارد
        # chunk‌های خالی را جایگزین می‌کنیم
        corpus = [tokens if tokens else ["__empty__"] for tokens in corpus]

        bm25 = BM25Okapi(corpus)

        logger.info(
            "BM25 index ساخته شد",
            extra={
                "workspace_id": workspace_id,
                "chunk_count": len(chunk_ids),
            },
        )

        return BM25Index(
            chunk_ids=chunk_ids,
            corpus=corpus,
            bm25=bm25,
        )


# Singleton manager — در سراسر برنامه یک instance
_index_manager: Optional[BM25IndexManager] = None


def get_bm25_index_manager() -> BM25IndexManager:
    """Singleton BM25IndexManager را برمی‌گرداند."""
    global _index_manager
    if _index_manager is None:
        _index_manager = BM25IndexManager()
    return _index_manager
