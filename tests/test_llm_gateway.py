"""Gateway behaviour: fallback policy, cost attribution and telemetry."""

from __future__ import annotations

import pytest

from app.core.errors import LLMContentError, LLMError
from app.llm.base import LLMProvider
from app.llm.gateway import CallContext, CallRecord, LLMGateway
from app.llm.pricing import estimate_cost_usd
from app.llm.types import Completion, CompletionRequest, Message, Usage
from app.models.enums import LLMPurpose


class FakeProvider(LLMProvider):
    def __init__(self, name: str, *, fail_with: Exception | None = None) -> None:
        self.name = name
        self.default_model = f"{name}-model"
        self._fail_with = fail_with
        self.calls = 0

    async def complete(self, request: CompletionRequest, *, model: str | None = None):
        self.calls += 1
        if self._fail_with is not None:
            raise self._fail_with
        return Completion(
            content=f"answer from {self.name}",
            tool_calls=[],
            usage=Usage(prompt_tokens=100, completion_tokens=50),
            model=model or self.default_model,
            provider=self.name,
            latency_ms=42,
        )

    async def embed(self, texts, *, model=None):
        return [[0.1] * 4 for _ in texts]

    async def health(self) -> bool:
        return True


class RecordingSink:
    def __init__(self) -> None:
        self.records: list[CallRecord] = []

    async def record(self, record: CallRecord) -> None:
        self.records.append(record)


def _request() -> CompletionRequest:
    return CompletionRequest(messages=[Message.user("hello")])


def _context() -> CallContext:
    return CallContext(purpose=LLMPurpose.BUYER_ASSISTANT)


async def test_successful_call_is_recorded_with_cost():
    sink = RecordingSink()
    gateway = LLMGateway(FakeProvider("anthropic"), sink=sink)

    completion = await gateway.complete(_request(), context=_context())

    assert completion.content == "answer from anthropic"
    assert len(sink.records) == 1
    record = sink.records[0]
    assert record.success is True
    assert record.purpose is LLMPurpose.BUYER_ASSISTANT
    assert record.cost_usd == estimate_cost_usd(
        Usage(prompt_tokens=100, completion_tokens=50), "anthropic-model", "anthropic"
    )
    assert record.fell_back_from is None


async def test_outage_falls_back_to_secondary_provider():
    primary = FakeProvider("anthropic", fail_with=LLMError("upstream down"))
    fallback = FakeProvider("openai_compat")
    sink = RecordingSink()
    gateway = LLMGateway(primary, fallback, sink=sink)

    completion = await gateway.complete(_request(), context=_context())

    assert completion.provider == "openai_compat"
    assert (primary.calls, fallback.calls) == (1, 1)
    # Both the failure and the recovery are accounted for.
    assert [r.success for r in sink.records] == [False, True]
    assert sink.records[1].fell_back_from == "anthropic"


async def test_bad_request_does_not_burn_the_fallback():
    """A malformed request will be malformed for the second provider too."""
    primary = FakeProvider("anthropic", fail_with=LLMContentError("schema rejected"))
    fallback = FakeProvider("openai_compat")
    gateway = LLMGateway(primary, fallback, sink=RecordingSink())

    with pytest.raises(LLMContentError):
        await gateway.complete(_request(), context=_context())
    assert fallback.calls == 0


async def test_failure_without_fallback_propagates_and_is_recorded():
    primary = FakeProvider("anthropic", fail_with=LLMError("upstream down"))
    sink = RecordingSink()
    gateway = LLMGateway(primary, None, sink=sink)

    with pytest.raises(LLMError):
        await gateway.complete(_request(), context=_context())

    assert len(sink.records) == 1
    assert sink.records[0].success is False
    assert sink.records[0].error_code == "llm_unavailable"


async def test_both_providers_failing_raises_the_fallback_error():
    primary = FakeProvider("anthropic", fail_with=LLMError("primary down"))
    fallback = FakeProvider("openai_compat", fail_with=LLMError("fallback down"))
    sink = RecordingSink()
    gateway = LLMGateway(primary, fallback, sink=sink)

    with pytest.raises(LLMError):
        await gateway.complete(_request(), context=_context())
    assert len(sink.records) == 2


async def test_telemetry_failure_never_breaks_the_call():
    class BrokenSink:
        async def record(self, record: CallRecord) -> None:
            raise RuntimeError("telemetry database is down")

    gateway = LLMGateway(FakeProvider("anthropic"), sink=BrokenSink())
    completion = await gateway.complete(_request(), context=_context())
    assert completion.content == "answer from anthropic"


async def test_self_hosted_models_are_costed_at_zero():
    sink = RecordingSink()
    gateway = LLMGateway(FakeProvider("openai_compat"), sink=sink)
    await gateway.complete(_request(), context=_context())
    assert sink.records[0].cost_usd == 0.0
    # Tokens and latency are still captured so throughput is comparable.
    assert sink.records[0].usage.total_tokens == 150
    assert sink.records[0].latency_ms == 42
