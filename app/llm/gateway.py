"""The single entry point for every language-model call.

Everything the application asks of a model goes through here so that three
concerns are handled once rather than at each call site: provider fallback,
cost and latency accounting, and a consistent error contract.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Protocol

from app.core.config import settings
from app.core.context import current_request_id
from app.core.errors import LLMContentError, LLMError
from app.core.logging import get_logger
from app.llm.base import LLMProvider
from app.llm.pricing import estimate_cost_usd
from app.llm.types import Completion, CompletionRequest, Usage
from app.models.enums import LLMPurpose

logger = get_logger(__name__)


@dataclass(slots=True)
class CallContext:
    """What this model call was for, so spend can be attributed."""

    purpose: LLMPurpose
    conversation_id: uuid.UUID | None = None
    document_id: uuid.UUID | None = None
    lead_id: uuid.UUID | None = None
    tool_iterations: int = 0
    extra: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class CallRecord:
    """One row's worth of telemetry, emitted whether the call succeeded or not."""

    purpose: LLMPurpose
    provider: str
    model: str
    usage: Usage
    cost_usd: float
    latency_ms: int
    success: bool
    tool_iterations: int = 0
    error_code: str | None = None
    error_detail: str | None = None
    fell_back_from: str | None = None
    conversation_id: uuid.UUID | None = None
    document_id: uuid.UUID | None = None
    lead_id: uuid.UUID | None = None
    request_id: str | None = None
    extra: dict[str, object] = field(default_factory=dict)


class TelemetrySink(Protocol):
    """Where call records go. The DB-backed implementation is a service."""

    async def record(self, record: CallRecord) -> None: ...


class NullSink:
    """Used in tests and scripts that do not care about accounting."""

    async def record(self, record: CallRecord) -> None:
        return None


class LLMGateway:
    def __init__(
        self,
        primary: LLMProvider,
        fallback: LLMProvider | None = None,
        sink: TelemetrySink | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.sink: TelemetrySink = sink or NullSink()

    async def complete(
        self,
        request: CompletionRequest,
        *,
        context: CallContext,
        model: str | None = None,
    ) -> Completion:
        """Complete against the primary provider, falling back on outage.

        A fallback is only attempted for :class:`LLMError` — a transport or
        availability problem. :class:`LLMContentError` means the request
        itself was wrong, and sending the same request to a second provider
        would only waste another call.
        """
        try:
            completion = await self._attempt(self.primary, request, context, model, None)
        except LLMError as primary_error:
            if self.fallback is None or isinstance(primary_error, LLMContentError):
                raise
            logger.warning(
                "llm.primary_failed_falling_back",
                primary=self.primary.name,
                fallback=self.fallback.name,
                error_code=primary_error.code,
            )
            # The fallback is usually a smaller self-hosted model, so the
            # answer may be weaker — but a weaker answer beats a 503.
            completion = await self._attempt(
                self.fallback, request, context, None, self.primary.name
            )
        return completion

    async def _attempt(
        self,
        provider: LLMProvider,
        request: CompletionRequest,
        context: CallContext,
        model: str | None,
        fell_back_from: str | None,
    ) -> Completion:
        started = time.perf_counter()
        try:
            completion = await provider.complete(request, model=model)
        except LLMError as exc:
            await self._emit(
                CallRecord(
                    purpose=context.purpose,
                    provider=provider.name,
                    model=model or provider.default_model,
                    usage=Usage(),
                    cost_usd=0.0,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    success=False,
                    tool_iterations=context.tool_iterations,
                    error_code=exc.code,
                    error_detail=exc.message[:500],
                    fell_back_from=fell_back_from,
                    conversation_id=context.conversation_id,
                    document_id=context.document_id,
                    lead_id=context.lead_id,
                    request_id=current_request_id(),
                    extra=dict(context.extra),
                )
            )
            raise

        cost = estimate_cost_usd(completion.usage, completion.model, completion.provider)
        await self._emit(
            CallRecord(
                purpose=context.purpose,
                provider=completion.provider,
                model=completion.model,
                usage=completion.usage,
                cost_usd=cost,
                latency_ms=completion.latency_ms,
                success=True,
                tool_iterations=context.tool_iterations,
                fell_back_from=fell_back_from,
                conversation_id=context.conversation_id,
                document_id=context.document_id,
                lead_id=context.lead_id,
                request_id=current_request_id(),
                extra=dict(context.extra),
            )
        )
        return completion

    async def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        if not texts:
            return []
        provider = get_embedding_provider()
        started = time.perf_counter()
        vectors = await provider.embed(texts, model=model)
        # Embedding servers rarely report usage; approximate for cost reports.
        approx_tokens = sum(len(text) // 4 for text in texts)
        await self._emit(
            CallRecord(
                purpose=LLMPurpose.EMBEDDING,
                provider=provider.name,
                model=model or settings.embedding_model,
                usage=Usage(prompt_tokens=approx_tokens),
                cost_usd=0.0,
                latency_ms=int((time.perf_counter() - started) * 1000),
                success=True,
                request_id=current_request_id(),
                extra={"batch_size": len(texts), "tokens_estimated": True},
            )
        )
        return vectors

    async def _emit(self, record: CallRecord) -> None:
        """Telemetry must never be the reason a request fails."""
        try:
            await self.sink.record(record)
        except Exception:
            logger.exception("llm.telemetry_write_failed", purpose=str(record.purpose))


# --- Provider construction -------------------------------------------------

_providers: dict[str, LLMProvider] = {}


def _build(name: str) -> LLMProvider:
    if name == "anthropic":
        from app.llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider()
    if name == "openai_compat":
        from app.llm.openai_compat_provider import OpenAICompatProvider

        return OpenAICompatProvider()
    raise LLMError(f"Unknown LLM provider '{name}'.", code="llm_provider_unknown")


def get_provider(name: str) -> LLMProvider:
    """Cached per process — providers hold HTTP connection pools."""
    if name not in _providers:
        _providers[name] = _build(name)
    return _providers[name]


def get_embedding_provider() -> LLMProvider:
    if settings.embedding_provider == "none":
        raise LLMError("Embeddings are disabled.", code="embeddings_disabled")
    return get_provider(settings.embedding_provider)


def build_gateway(sink: TelemetrySink | None = None) -> LLMGateway:
    primary = get_provider(settings.llm_provider)
    fallback: LLMProvider | None = None
    if (
        settings.llm_fallback_provider
        and settings.llm_fallback_provider != settings.llm_provider
    ):
        try:
            fallback = get_provider(settings.llm_fallback_provider)
        except LLMError:
            # A missing fallback should not stop the service from starting.
            logger.warning(
                "llm.fallback_unavailable", provider=settings.llm_fallback_provider
            )
    return LLMGateway(primary=primary, fallback=fallback, sink=sink)


async def close_providers() -> None:
    for provider in list(_providers.values()):
        await provider.aclose()
    _providers.clear()
