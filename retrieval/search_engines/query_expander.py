"""
Query Expander — بازنویسی و گسترش Query

این ماژول query کاربر را برای بهبود recall بهینه می‌کند:

  ۱. Query Cleaning: حذف کلمات زائد، نرمال‌سازی
  ۲. Query Expansion: اضافه کردن synonyms و اصطلاحات مرتبط
  ۳. HyDE (Hypothetical Document Embedding): تولید یک پاسخ فرضی
     برای embedding به‌جای query خام — بهبود چشمگیر در recall

در MVP فقط Query Cleaning فعال است.
HyDE در صورت داشتن LLM Provider فعال می‌شود.
"""

from __future__ import annotations

import logging
import re
import unicodedata

logger = logging.getLogger(__name__)

# کلمات توقف فارسی و انگلیسی که اطلاعاتی ندارند
_PERSIAN_STOPWORDS = {
    "است", "که", "در", "به", "از", "این", "با", "را",
    "می", "آیا", "چه", "چیست", "کدام", "چگونه",
}
_ENGLISH_STOPWORDS = {
    "is", "are", "was", "were", "what", "how", "which",
    "the", "a", "an", "of", "in", "on", "at",
}


class QueryExpander:
    """
    پیاده‌سازی query expansion برای بهبود recall.

    در MVP فقط cleaning و normalization انجام می‌شود.
    HyDE به ILLMProvider وابسته است و اختیاری است.
    """

    def __init__(
        self,
        llm_provider=None,
        enable_hyde: bool = False,
    ) -> None:
        """
        Args:
            llm_provider:  ILLMProvider برای HyDE (اختیاری)
            enable_hyde:   فعال‌سازی HyDE expansion
        """
        self._llm = llm_provider
        self._enable_hyde = enable_hyde and llm_provider is not None

    async def expand(self, query: str) -> str:
        """
        Query را پاکسازی و گسترش می‌دهد.

        Args:
            query: query خام کاربر

        Returns:
            query بهینه‌شده برای embedding
        """
        if not query or not query.strip():
            raise ValueError("query نمی‌تواند خالی باشد")

        # ۱. نرمال‌سازی پایه
        cleaned = self._normalize(query)

        # ۲. HyDE — اگر فعال باشد
        if self._enable_hyde and self._llm:
            try:
                cleaned = await self._apply_hyde(cleaned)
            except Exception as e:
                logger.warning(
                    "HyDE expansion ناموفق بود — از query اصلی استفاده می‌شود",
                    extra={"error": str(e)},
                )

        logger.debug(
            "Query expansion",
            extra={"original": query[:100], "expanded": cleaned[:100]},
        )
        return cleaned

    def expand_sync(self, query: str) -> str:
        """
        نسخه synchronous برای استفاده در contexts غیر-async.

        فقط cleaning بدون HyDE.
        """
        return self._normalize(query)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(query: str) -> str:
        """
        نرمال‌سازی Unicode و پاکسازی whitespace.

        - NFC normalization
        - حذف کاراکترهای کنترلی
        - فاصله‌های چندگانه → یک فاصله
        - trim
        """
        # Unicode NFC
        query = unicodedata.normalize("NFC", query)
        # حذف کاراکترهای کنترلی
        query = re.sub(r"[\x00-\x1f\x7f]", " ", query)
        # چند فاصله → یک فاصله
        query = re.sub(r"\s+", " ", query)
        return query.strip()

    async def _apply_hyde(self, query: str) -> str:
        """
        HyDE: Hypothetical Document Embedding.

        از LLM می‌خواهد یک پاسخ فرضی کوتاه تولید کند.
        این پاسخ فرضی به‌جای query خام embed می‌شود
        تا فضای embedding نزدیک‌تر به پاسخ واقعی باشد.

        Args:
            query: query نرمال‌شده

        Returns:
            پاسخ فرضی کوتاه برای embedding
        """
        hyde_prompt = (
            f"یک پاسخ کوتاه و واقعی (۲-۳ جمله) برای این سؤال بنویس:\n"
            f"سؤال: {query}\n"
            f"پاسخ:"
        )

        # از ILLMProvider.generate() استفاده می‌کنیم
        from core.models.domain import RetrievedContext
        result = await self._llm.generate(
            prompt=hyde_prompt,
            context=RetrievedContext(
                chunks=[], scores=[], sources=[], token_budget_used=0
            ),
            system_prompt="تو یک دستیار تخصصی هستی. فقط پاسخ کوتاه بده.",
        )

        hypothesis = result.answer.strip()
        if len(hypothesis) < 20:
            return query  # پاسخ خیلی کوتاه — از query اصلی استفاده می‌کنیم

        # ترکیب query اصلی + پاسخ فرضی برای embedding غنی‌تر
        return f"{query}\n{hypothesis}"
