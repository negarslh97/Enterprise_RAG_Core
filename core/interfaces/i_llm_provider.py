"""
Interface: ILLMProvider

Defines the vendor-agnostic contract for Large Language Model providers.

Business logic in the generation layer never imports from openai, anthropic,
or ollama directly. Only this interface is used, ensuring local and cloud
providers are interchangeable via a single config change.
"""

from abc import ABC, abstractmethod
from typing import AsyncIterator

from core.models.domain import GenerationResult, RetrievedContext


class ILLMProvider(ABC):
    """
    Abstract base class for LLM providers.

    Each provider (OpenAI, Claude, Ollama/vLLM) implements this interface
    so that the prompt manager and API layer remain provider-agnostic.
    """

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        context: RetrievedContext,
        system_prompt: str | None = None,
        **kwargs,
    ) -> GenerationResult:
        """
        Generate a complete response (non-streaming).

        Args:
            prompt:        The formatted user prompt (query + instructions).
            context:       The assembled retrieval context to ground the answer.
            system_prompt: Optional override for the system message.
            **kwargs:      Provider-specific parameters (temperature, etc.).

        Returns:
            A GenerationResult with the answer, sources, and token usage.
        """
        ...

    @abstractmethod
    async def stream(
        self,
        prompt: str,
        context: RetrievedContext,
        system_prompt: str | None = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        """
        Stream response tokens incrementally (for real-time UI).

        Args:
            Same as generate().

        Yields:
            Text delta strings as they arrive from the provider.
        """
        ...

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable provider name for logging (e.g. 'openai', 'claude')."""
        ...
