"""
Recursive Chunker — پیاده‌سازی Strategy Pattern برای تقطیع بازگشتی

الگوریتم:
  ۱. متن را با جداکننده‌های سلسله‌مراتبی تقسیم می‌کند:
     paragraph (\\n\\n) → line (\\n) → sentence (. ! ?) → word ( ) → character
  ۲. هر بخش که از chunk_size بزرگ‌تر باشد را با جداکننده کوچک‌تر دوباره تقسیم می‌کند
  ۳. بخش‌های کوچک را تا رسیدن به chunk_size با هم ترکیب می‌کند
  ۴. پنجره هم‌پوشانی (overlap) را برای حفظ context اعمال می‌کند

این رویکرد مشابه RecursiveCharacterTextSplitter در LangChain است
اما بدون وابستگی به آن کتابخانه.
"""

from __future__ import annotations

import re
import logging
from typing import Optional

from core.interfaces.i_chunker import IChunker
from core.models.domain import Chunk

logger = logging.getLogger(__name__)

# جداکننده‌های سلسله‌مراتبی — از درشت به ریز
_DEFAULT_SEPARATORS = [
    "\n\n",   # پاراگراف
    "\n",     # خط
    "۔",     # نقطه فارسی
    ". ",    # جمله انگلیسی (با فاصله بعد)
    "! ",
    "? ",
    "؟ ",    # علامت سؤال فارسی
    "، ",    # ویرگول فارسی
    ", ",
    " ",     # کلمه
    "",      # کاراکتر (آخرین گزینه)
]


class RecursiveChunker(IChunker):
    """
    پیاده‌سازی تقطیع بازگشتی با هم‌پوشانی.

    پارامترها از Settings.chunking خوانده می‌شوند اما می‌توان
    آن‌ها را در سازنده override کرد — مفید برای domain extensions.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        separators: Optional[list[str]] = None,
        length_function: Optional[callable] = None,
    ) -> None:
        """
        Args:
            chunk_size:       حداکثر تعداد توکن (یا کاراکتر) هر chunk
            chunk_overlap:    هم‌پوشانی بین chunk‌های مجاور
            separators:       جداکننده‌های سفارشی (None = پیش‌فرض)
            length_function:  تابع اندازه‌گیری (None = len کاراکتری)
        """
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) باید کمتر از "
                f"chunk_size ({chunk_size}) باشد"
            )
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._separators = separators or _DEFAULT_SEPARATORS
        self._length_fn = length_function or (lambda t: len(t))

    # ------------------------------------------------------------------
    # IChunker
    # ------------------------------------------------------------------

    @property
    def strategy_name(self) -> str:
        return "recursive"

    def chunk(
        self,
        text: str,
        document_id: str,
        workspace_id: str,
        tenant_id: str,
    ) -> list[Chunk]:
        """
        متن را به لیستی از Chunk تبدیل می‌کند.

        Args:
            text:         متن پاکسازی‌شده از processor
            document_id:  برای فیلد document_id هر Chunk
            workspace_id: برای فیلتر tenant isolation
            tenant_id:    برای فیلتر tenant isolation

        Returns:
            لیست Chunk مرتب‌شده با chunk_index متوالی
        """
        if not text or not text.strip():
            logger.warning(
                "متن خالی به chunker رسید",
                extra={"document_id": document_id},
            )
            return []

        # تقسیم بازگشتی
        raw_splits = self._split_recursive(text.strip(), self._separators)

        # ترکیب با هم‌پوشانی
        merged = self._merge_with_overlap(raw_splits)

        # ساخت Chunk objects
        chunks: list[Chunk] = []
        for idx, content in enumerate(merged):
            content = content.strip()
            if not content:
                continue
            chunks.append(
                Chunk(
                    document_id=document_id,
                    workspace_id=workspace_id,
                    tenant_id=tenant_id,
                    content=content,
                    chunk_index=idx,
                    token_count=self._estimate_tokens(content),
                )
            )

        logger.debug(
            "Chunking کامل شد",
            extra={
                "document_id": document_id,
                "chunk_count": len(chunks),
                "strategy": self.strategy_name,
            },
        )
        return chunks

    # ------------------------------------------------------------------
    # Core splitting logic
    # ------------------------------------------------------------------

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        """
        متن را با سلسله‌مراتب جداکننده‌ها تقسیم می‌کند.

        اگر با جداکننده فعلی قطعه‌ای هنوز بزرگ‌تر از chunk_size باشد،
        آن قطعه را با جداکننده بعدی دوباره تقسیم می‌کند.
        """
        if not separators:
            # هیچ جداکننده‌ای نمانده — برش خام بر اساس اندازه
            return self._hard_split(text)

        separator = separators[0]
        remaining_separators = separators[1:]

        # تقسیم با جداکننده فعلی
        if separator:
            splits = text.split(separator)
        else:
            splits = list(text)  # تقسیم کاراکتری

        final_splits: list[str] = []
        for split in splits:
            split = split.strip()
            if not split:
                continue
            if self._length_fn(split) <= self._chunk_size:
                final_splits.append(split)
            else:
                # این قطعه هنوز بزرگ است — با جداکننده ریزتر دوباره تقسیم
                sub_splits = self._split_recursive(split, remaining_separators)
                final_splits.extend(sub_splits)

        return final_splits

    def _hard_split(self, text: str) -> list[str]:
        """
        برش اجباری بر اساس اندازه — آخرین گزینه.

        وقتی هیچ جداکننده‌ای کار نکند، متن را به برش‌های مساوی تقسیم می‌کند.
        """
        splits = []
        for i in range(0, len(text), self._chunk_size):
            splits.append(text[i:i + self._chunk_size])
        return splits

    # ------------------------------------------------------------------
    # Overlap merging
    # ------------------------------------------------------------------

    def _merge_with_overlap(self, splits: list[str]) -> list[str]:
        """
        قطعات کوچک را ترکیب کرده و هم‌پوشانی اعمال می‌کند.

        الگوریتم:
          - قطعات را یکی‌یکی اضافه می‌کنیم تا به chunk_size برسیم
          - وقتی پر شد، chunk فعلی را ذخیره می‌کنیم
          - chunk_overlap کاراکتر انتهای chunk قبلی را در chunk جدید نگه می‌داریم
        """
        if not splits:
            return []

        chunks: list[str] = []
        current_parts: list[str] = []
        current_length = 0

        for split in splits:
            split_length = self._length_fn(split)

            # اگر این قطعه به‌تنهایی از chunk_size بزرگ‌تر است
            if split_length > self._chunk_size:
                if current_parts:
                    chunks.append(" ".join(current_parts))
                    current_parts, current_length = self._create_overlap_buffer(
                        current_parts
                    )
                chunks.append(split)
                continue

            # اگر اضافه کردن این قطعه از chunk_size رد می‌شود
            if current_length + split_length > self._chunk_size and current_parts:
                chunks.append(" ".join(current_parts))
                current_parts, current_length = self._create_overlap_buffer(
                    current_parts
                )

            current_parts.append(split)
            current_length += split_length

        # آخرین chunk
        if current_parts:
            chunks.append(" ".join(current_parts))

        return chunks

    def _create_overlap_buffer(
        self, parts: list[str]
    ) -> tuple[list[str], int]:
        """
        بافر هم‌پوشانی برای chunk بعدی می‌سازد.

        از انتهای parts تا chunk_overlap کاراکتر را نگه می‌دارد.

        Returns:
            (new_parts, total_length)
        """
        if self._chunk_overlap == 0:
            return [], 0

        overlap_parts: list[str] = []
        overlap_length = 0

        for part in reversed(parts):
            part_len = self._length_fn(part)
            if overlap_length + part_len > self._chunk_overlap:
                break
            overlap_parts.insert(0, part)
            overlap_length += part_len

        return overlap_parts, overlap_length

    # ------------------------------------------------------------------
    # Token estimation
    # ------------------------------------------------------------------

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """
        تخمین تعداد توکن.

        اگر tiktoken موجود باشد از آن استفاده می‌کند؛
        در غیر این صورت از تقریب ۱ توکن = ۴ کاراکتر.
        """
        try:
            import tiktoken
            enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text))
        except (ImportError, Exception):
            return max(1, len(text) // 4)
