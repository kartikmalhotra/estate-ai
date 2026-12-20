"""The provider interface every language-model backend implements."""

from __future__ import annotations

import abc

from app.llm.types import Completion, CompletionRequest


class LLMProvider(abc.ABC):
    """A chat-completions backend that supports tool calling.

    Implementations translate :class:`CompletionRequest` to their wire format
    and normalise the response, including token usage. They raise
    :class:`app.core.errors.LLMError` for transport failures and
    :class:`app.core.errors.LLMContentError` for responses that arrive but
    cannot be used.
    """

    name: str
    default_model: str

    @abc.abstractmethod
    async def complete(self, request: CompletionRequest, *, model: str | None = None) -> Completion:
        """Run one completion. Does not loop over tool calls."""

    @abc.abstractmethod
    async def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        """Embed texts for similarity search."""

    @abc.abstractmethod
    async def health(self) -> bool:
        """Cheap reachability check for the readiness probe."""

    async def aclose(self) -> None:
        """Release connection pools held by the provider.

        Optional: not every backend holds one, so this is a concrete
        no-op rather than an abstract method.
        """
        return None
