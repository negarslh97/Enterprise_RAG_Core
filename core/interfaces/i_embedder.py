"""
Interface: IEmbedder

Defines the abstraction layer for embedding providers.

Switching between OpenAI, local Sentence-Transformers, or Ollama
requires only a config change — the indexing pipeline and retrieval
engine are completely unaware of the underlying model.
"""

from abc import ABC, abstractmethod

from core.models.domain import Chunk, Embedding


class IEmbedder(ABC):
    """
    Abstract base class for text embedding providers.

    Implements both batch document embedding and single query embedding
    to allow different optimisations for each use-case.
    """

    @abstractmethod
    async def embed(self, chunks: list[Chunk]) -> list[Embedding]:
        """
        Embed a batch of document chunks.

        Implementations should respect batching internally to avoid
        hitting provider rate limits.

        Args:
            chunks: The Chunk objects to embed.

        Returns:
            Embedding objects in the same order as the input chunks.
        """
        ...

    @abstractmethod
    async def embed_query(self, query: str) -> list[float]:
        """
        Embed a single retrieval query.

        Query embedding may use a separate model or endpoint optimised
        for asymmetric retrieval (e.g. OpenAI's query vs document models).

        Args:
            query: The raw user query string.

        Returns:
            Dense vector as a list of floats.
        """
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the underlying model for storage in Embedding.model_name."""
        ...

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Output vector dimensionality (must match pgvector column definition)."""
        ...
