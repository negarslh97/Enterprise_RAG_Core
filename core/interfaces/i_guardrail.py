"""
Interface: IGuardrail

Defines the contract for safety and compliance guardrails.

Three guardrail types exist (mirroring the folder structure):
  - Input guard:     validates the user query before retrieval
  - Retrieval guard: validates retrieved chunks (PII masking, relevance)
  - Output guard:    validates LLM output (hallucination detection)

All return a GuardrailResult so the API layer can decide how to respond.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class GuardrailResult:
    """Result of a guardrail check."""

    passed: bool
    reason: str | None = None
    modified_content: str | None = None  # Set when content is redacted/modified
    metadata: dict = field(default_factory=dict)


class IGuardrail(ABC):
    """
    Abstract base class for content safety guardrails.

    The guardrail chain is applied at three pipeline stages:
    input → retrieval → output. Each stage may have multiple
    pluggable guardrails (e.g. PII redactor + hallucination checker).
    """

    @abstractmethod
    async def check(self, content: str, context: dict | None = None) -> GuardrailResult:
        """
        Run a safety check on the provided content.

        Args:
            content: Text to validate (query, chunk content, or LLM output).
            context: Optional surrounding context (session metadata, etc.).

        Returns:
            GuardrailResult indicating pass/fail and any modified content.
        """
        ...

    @property
    @abstractmethod
    def guardrail_name(self) -> str:
        """Identifier used in logs and observability (e.g. 'pii_redactor')."""
        ...
