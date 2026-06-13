"""
Interface: IProcessor

Defines the contract for document post-processing steps
such as text cleaning and metadata extraction.
"""

from abc import ABC, abstractmethod

from core.models.domain import Document


class IProcessor(ABC):
    """
    Abstract base class for document processors.

    Processors transform raw document text (cleaning, normalization,
    metadata extraction) before it reaches the chunking layer.
    """

    @abstractmethod
    async def process(self, document: Document, raw_text: str) -> tuple[Document, str]:
        """
        Process a document and its raw text.

        Args:
            document: The document domain object to enrich.
            raw_text:  The raw extracted text from the connector.

        Returns:
            A tuple of (updated Document, cleaned text).
        """
        ...
