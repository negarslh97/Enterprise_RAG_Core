"""
Interface: IChunker

Defines the Strategy Pattern contract for all text chunking strategies.

By programming to this interface, the pipeline can swap between
RecursiveChunker, SemanticChunker, or domain-specific chunkers
(e.g. MedicalChunker) with zero changes to the calling code.
"""

from abc import ABC, abstractmethod

from core.models.domain import Chunk


class IChunker(ABC):
    """
    Abstract base class for chunking strategies.

    Implementations follow the Strategy Pattern so that the indexing
    pipeline depends only on this interface, not on any concrete chunker.
    """

    @abstractmethod
    def chunk(self, text: str, document_id: str, workspace_id: str, tenant_id: str) -> list[Chunk]:
        """
        Split text into a list of Chunk domain objects.

        Args:
            text:         The cleaned document text to split.
            document_id:  Parent document identifier.
            workspace_id: Propagated for metadata filtering.
            tenant_id:    Propagated for tenant isolation.

        Returns:
            Ordered list of Chunk objects with sequential chunk_index values.
        """
        ...

    @property
    @abstractmethod
    def strategy_name(self) -> str:
        """Human-readable name for logging and observability (e.g. 'recursive')."""
        ...
