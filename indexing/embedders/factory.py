"""
Embedder Factory — ساخت embedder بر اساس تنظیمات

تنها نقطه‌ای که Pipeline به provider واقعی وابسته است.
تمام لایه‌های دیگر فقط IEmbedder می‌بینند.
"""

from __future__ import annotations

import logging

from core.config.settings import EmbeddingSettings, SecuritySettings
from core.interfaces.i_embedder import IEmbedder

logger = logging.getLogger(__name__)


def create_embedder(
    embedding_settings: EmbeddingSettings,
    security_settings: SecuritySettings,
) -> IEmbedder:
    """
    یک IEmbedder بر اساس تنظیمات می‌سازد.

    Args:
        embedding_settings: تنظیمات مدل و ابعاد
        security_settings:  کلیدهای API

    Returns:
        IEmbedder پیاده‌سازی‌شده آماده استفاده

    Raises:
        ValueError:  اگر provider ناشناخته باشد
        RuntimeError: اگر API key مورد نیاز موجود نباشد
    """
    provider = embedding_settings.provider.lower()

    if provider == "openai":
        if not security_settings.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY در environment variables تنظیم نشده است"
            )
        from indexing.embedders.openai_embedder import OpenAIEmbedder

        logger.info("Embedder انتخاب شد: OpenAI", extra={"model": embedding_settings.model})
        return OpenAIEmbedder(
            api_key=security_settings.openai_api_key,
            model=embedding_settings.model,
            dimensions=embedding_settings.dimensions,
            batch_size=embedding_settings.batch_size,
        )

    if provider == "jina":
        # Jina از همان کلید anthropic استفاده نمی‌کند — یک env var جداگانه
        import os
        jina_key = os.environ.get("JINA_API_KEY", "")
        if not jina_key:
            raise RuntimeError(
                "JINA_API_KEY در environment variables تنظیم نشده است"
            )
        from indexing.embedders.jina_embedder import JinaEmbedder

        logger.info("Embedder انتخاب شد: Jina", extra={"model": embedding_settings.model})
        return JinaEmbedder(
            api_key=jina_key,
            model=embedding_settings.model,
            dimensions=embedding_settings.dimensions,
            batch_size=embedding_settings.batch_size,
        )

    if provider == "local":
        from indexing.embedders.local_embedder import LocalEmbedder

        model = embedding_settings.model or "all-MiniLM-L6-v2"
        logger.info("Embedder انتخاب شد: Local", extra={"model": model})
        return LocalEmbedder(
            model_name=model,
            batch_size=embedding_settings.batch_size,
        )

    raise ValueError(
        f"Embedding provider ناشناخته: '{provider}'\n"
        f"مقادیر مجاز: ['openai', 'jina', 'local']"
    )
