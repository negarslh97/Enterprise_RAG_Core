"""
Chunker Factory — ساخت chunker بر اساس تنظیمات

Pipeline به‌جای import مستقیم از factory استفاده می‌کند.
این الگو جایگزینی استراتژی را در runtime ممکن می‌سازد.
"""

from __future__ import annotations

import logging

from core.config.settings import ChunkingSettings
from core.interfaces.i_chunker import IChunker
from indexing.chunkers.recursive_chunker import RecursiveChunker
from indexing.chunkers.semantic_chunker import SemanticChunker

logger = logging.getLogger(__name__)


def create_chunker(settings: ChunkingSettings) -> IChunker:
    """
    یک IChunker بر اساس تنظیمات می‌سازد.

    Args:
        settings: ChunkingSettings از core.config

    Returns:
        یک پیاده‌سازی IChunker آماده استفاده

    Raises:
        ValueError: اگر strategy ناشناخته باشد
    """
    strategy = settings.strategy.lower()

    if strategy == "recursive":
        logger.info(
            "Chunker انتخاب شد",
            extra={
                "strategy": "recursive",
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
            },
        )
        return RecursiveChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    if strategy == "semantic":
        logger.info(
            "Chunker انتخاب شد",
            extra={
                "strategy": "semantic",
                "chunk_size": settings.chunk_size,
            },
        )
        return SemanticChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    raise ValueError(
        f"استراتژی chunking ناشناخته: '{strategy}'\n"
        f"استراتژی‌های پشتیبانی‌شده: ['recursive', 'semantic']"
    )
