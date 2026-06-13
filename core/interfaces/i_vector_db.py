"""
Interface: IVectorDB

Defines the contract for the vector storage layer.

The MVP implementation uses PostgreSQL + pgvector. This interface
allows a future migration to Qdrant or Weaviate without touching
the retrieval engine or any other layer.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class VectorSearchResult:
    """A single result returned by a vector similarity search."""

    chunk_id: str
    score: float
    metadata: dict  # tenant_id, workspace_id, document_id, etc.


class IVectorDB(ABC):
    """
    Abstract base class for vector database operations.

    All methods enforce tenant/workspace filtering to guarantee
    logical data isolation between tenants (TSD Section 7).
    """

    @abstractmethod
    async def upsert(
        self,
        chunk_id: str,
        vector: list[float],
        metadata: dict,
    ) -> None:
        """
        Insert or update a vector entry.

        Args:
            chunk_id: The unique identifier of the chunk.
            vector:   Dense embedding vector.
            metadata: Must include tenant_id and workspace_id for isolation.
        """
        ...

    @abstractmethod
    async def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict,
    ) -> list[VectorSearchResult]:
        """
        Perform approximate nearest-neighbour search.

        Args:
            query_vector: The embedded query vector.
            top_k:        Number of results to return.
            filters:      Mandatory metadata filters (must contain tenant_id
                          and workspace_id for isolation).

        Returns:
            Ranked list of VectorSearchResult, best match first.
        """
        ...

    @abstractmethod
    async def delete(self, chunk_id: str) -> None:
        """
        Remove a vector entry by chunk_id.

        Args:
            chunk_id: The chunk whose vector should be deleted.
        """
        ...
