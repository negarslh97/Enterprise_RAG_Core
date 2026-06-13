"""
Interface: IConnector

Defines the contract for all document source connectors
(e.g. PDF, DOCX, API, SharePoint in future phases).

Any new connector must implement this interface to plug into
the ingestion pipeline without touching pipeline.py.
"""

from abc import ABC, abstractmethod
from typing import AsyncIterator

from core.models.domain import Document


class IConnector(ABC):
    """
    Abstract base class for document source connectors.

    Connectors are responsible for reading raw bytes or text
    from a source and producing a Document domain object.
    """

    @abstractmethod
    async def load(self, source: str | bytes, metadata: dict) -> Document:
        """
        Load a document from a source.

        Args:
            source: File path, URL, or raw bytes depending on connector type.
            metadata: Caller-supplied metadata (tenant_id, workspace_id, etc.).

        Returns:
            A Document domain object with status=PENDING.
        """
        ...

    @abstractmethod
    async def stream(self, source: str | bytes) -> AsyncIterator[str]:
        """
        Stream document text in chunks (for large files).

        Args:
            source: Same as `load`.

        Yields:
            Raw text segments.
        """
        ...

    @property
    @abstractmethod
    def supported_extensions(self) -> list[str]:
        """
        List of file extensions this connector handles (e.g. ['.pdf']).
        Used by the pipeline to route files to the correct connector.
        """
        ...
