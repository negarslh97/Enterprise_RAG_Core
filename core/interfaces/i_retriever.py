"""
Interface: IRetriever

Defines the contract for the retrieval engine layer.

Separating retrieval from vector DB access allows hybrid search
implementations (Semantic + BM25) to be swapped or tuned
without modifying the generation layer.
"""

from abc import ABC, abstractmethod

from core.models.domain import Chunk, RetrievalSession


class IRetriever(ABC):
    """
    Abstract base class for retrieval strategies.
    """

    @abstractmethod
    async def retrieve(
        self,
        query: str,
        workspace_id: str,
        tenant_id: str,
        top_k: int = 10,
        filters: dict | None = None,
    ) -> RetrievalSession:
        """
        Semantic (dense vector) retrieval.

        Args:
            query:        The user's raw query string.
            workspace_id: Scope results to this workspace.
            tenant_id:    Enforce tenant isolation.
            top_k:        Maximum number of chunks to return.
            filters:      Optional additional metadata filters (e.g. tags).

        Returns:
            A RetrievalSession with retrieved chunk IDs and scores.
        """
        ...

    @abstractmethod
    async def retrieve_hybrid(
        self,
        query: str,
        workspace_id: str,
        tenant_id: str,
        top_k: int = 10,
        alpha: float = 0.5,
        filters: dict | None = None,
    ) -> RetrievalSession:
        """
        Hybrid retrieval combining semantic search with BM25 keyword search.

        Args:
            query:        The user's raw query string.
            workspace_id: Scope results to this workspace.
            tenant_id:    Enforce tenant isolation.
            top_k:        Maximum number of chunks to return.
            alpha:        Blend factor — 0.0 = pure BM25, 1.0 = pure semantic.
            filters:      Optional additional metadata filters.

        Returns:
            A RetrievalSession with fused and ranked chunk IDs and scores.
        """
        ...
