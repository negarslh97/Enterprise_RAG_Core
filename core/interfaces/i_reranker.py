"""
Interface: IReranker

Defines the Pluggable Reranker contract (TSD Section 5 / MVP Section 5.3).

The reranker is an optional layer between retrieval and generation.
In simple deployments it is disabled; in high-accuracy domains
(medical, legal) a CrossEncoder reranker is activated via config.
"""

from abc import ABC, abstractmethod

from core.models.domain import Chunk


class IReranker(ABC):
    """
    Abstract base class for reranking models.

    Implementations score (query, chunk) pairs and return chunks
    in descending relevance order, discarding the lowest-scoring ones.
    """

    @abstractmethod
    async def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        top_k: int | None = None,
    ) -> list[tuple[Chunk, float]]:
        """
        Rerank a list of retrieved chunks against a query.

        Args:
            query:  The original user query.
            chunks: Candidate chunks from the retrieval layer.
            top_k:  If provided, return only the top-k results.

        Returns:
            List of (Chunk, score) tuples sorted by score descending.
        """
        ...
