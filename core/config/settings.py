"""
Central configuration management for the RAG platform.

Uses Pydantic BaseSettings to load from environment variables or a .env file.
Profile-based config (Dev, Prod) is handled via the APP_ENV variable.
"""

from enum import Enum
from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings


class AppEnvironment(str, Enum):
    """Supported deployment environments."""
    DEV = "dev"
    PROD = "prod"
    TEST = "test"


class DatabaseSettings(BaseSettings):
    """PostgreSQL + pgvector connection settings."""

    host: str = Field(default="localhost", alias="DB_HOST")
    port: int = Field(default=5432, alias="DB_PORT")
    name: str = Field(default="rag_db", alias="DB_NAME")
    user: str = Field(default="rag_user", alias="DB_USER")
    password: str = Field(default="changeme", alias="DB_PASSWORD")
    pool_size: int = Field(default=10, alias="DB_POOL_SIZE")
    max_overflow: int = Field(default=20, alias="DB_MAX_OVERFLOW")

    @property
    def url(self) -> str:
        """Async-compatible SQLAlchemy connection URL."""
        return (
            f"postgresql+asyncpg://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.name}"
        )

    @property
    def sync_url(self) -> str:
        """Sync SQLAlchemy connection URL (used by Alembic migrations)."""
        return (
            f"postgresql+psycopg2://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.name}"
        )

    model_config = {"env_file": ".env", "populate_by_name": True, "extra": "ignore"}


class EmbeddingSettings(BaseSettings):
    """Settings for the embedding provider."""

    provider: str = Field(default="openai", alias="EMBEDDING_PROVIDER")
    model: str = Field(default="text-embedding-3-small", alias="EMBEDDING_MODEL")
    dimensions: int = Field(default=1536, alias="EMBEDDING_DIMENSIONS")
    batch_size: int = Field(default=100, alias="EMBEDDING_BATCH_SIZE")

    # Local / Ollama embedder
    local_base_url: Optional[str] = Field(default=None, alias="LOCAL_EMBEDDING_URL")

    model_config = {"env_file": ".env", "populate_by_name": True, "extra": "ignore"}


class LLMSettings(BaseSettings):
    """Settings for the LLM provider."""

    provider: str = Field(default="openai", alias="LLM_PROVIDER")
    model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")
    temperature: float = Field(default=0.2, alias="LLM_TEMPERATURE")
    max_tokens: int = Field(default=2048, alias="LLM_MAX_TOKENS")

    # Provider-specific base URLs (for Ollama / vLLM)
    base_url: Optional[str] = Field(default=None, alias="LLM_BASE_URL")

    model_config = {"env_file": ".env", "populate_by_name": True, "extra": "ignore"}


class RetrievalSettings(BaseSettings):
    """Settings for the retrieval and reranking layer."""

    top_k: int = Field(default=10, alias="RETRIEVAL_TOP_K")
    reranker_enabled: bool = Field(default=False, alias="RERANKER_ENABLED")
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2", alias="RERANKER_MODEL"
    )
    hybrid_alpha: float = Field(
        default=0.5,
        alias="HYBRID_ALPHA",
        description="Weight for semantic vs BM25 scores (0=BM25, 1=semantic)",
    )

    model_config = {"env_file": ".env", "populate_by_name": True, "extra": "ignore"}


class ChunkingSettings(BaseSettings):
    """Settings for the document chunking strategy."""

    chunk_size: int = Field(default=512, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=64, alias="CHUNK_OVERLAP")
    strategy: str = Field(
        default="recursive",
        alias="CHUNKING_STRATEGY",
        description="'recursive' or 'semantic'",
    )

    model_config = {"env_file": ".env", "populate_by_name": True, "extra": "ignore"}


class SecuritySettings(BaseSettings):
    """API keys and security-related settings."""

    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    anthropic_api_key: Optional[str] = Field(default=None, alias="ANTHROPIC_API_KEY")
    secret_key: str = Field(
        default="super-secret-change-in-prod", alias="SECRET_KEY"
    )

    model_config = {"env_file": ".env", "populate_by_name": True, "extra": "ignore"}


class Settings(BaseSettings):
    """
    Root settings object — aggregates all sub-settings.

    Load order: environment variables → .env file → defaults.
    """

    app_env: AppEnvironment = Field(default=AppEnvironment.DEV, alias="APP_ENV")
    app_name: str = Field(default="enterprise-rag-core", alias="APP_NAME")
    debug: bool = Field(default=False, alias="DEBUG")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Sub-settings are instantiated directly so each group reads its own aliases
    db: DatabaseSettings = DatabaseSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    llm: LLMSettings = LLMSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    chunking: ChunkingSettings = ChunkingSettings()
    security: SecuritySettings = SecuritySettings()

    model_config = {"env_file": ".env", "populate_by_name": True, "extra": "ignore"}

    @property
    def is_production(self) -> bool:
        return self.app_env == AppEnvironment.PROD


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return a cached singleton Settings instance.

    Use FastAPI's Depends(get_settings) for dependency injection.
    """
    return Settings()
