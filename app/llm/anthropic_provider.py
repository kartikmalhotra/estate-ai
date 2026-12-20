"""Claude, via the Anthropic Messages API."""

from __future__ import annotations

import json
import time
from typing import Any

import anthropic
from anthropic import AsyncAnthropic

from app.core.config import settings
from app.core.errors import LLMContentError, LLMError
from app.llm.base import LLMProvider
from app.llm.types import Completion, CompletionRequest, Message, ToolCall, Usage

# Appended when json_mode is set: Anthropic has no response_format flag, so
# the contract is stated in the prompt and the result is parsed defensively.
_JSON_INSTRUCTION = (
    "Respond with a single valid JSON object and nothing else. "
    "No prose, no explanation, no markdown fences."
)


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        key = api_key or settings.anthropic_api_key
        if not key:
            raise LLMError(
                "ANTHROPIC_API_KEY is not configured.", code="llm_not_configured"
            )
        self.default_model = model or settings.anthropic_model
        self._client = AsyncAnthropic(
            api_key=key,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )

    # --- Wire format -------------------------------------------------------

    @staticmethod
    def _render_messages(messages: list[Message]) -> list[dict[str, Any]]:
        """Translate to Anthropic's content-block format.

        Tool results must be ``user`` turns containing ``tool_result`` blocks,
        and every ``tool_use`` must be answered, or the API rejects the turn.
        """
        rendered: list[dict[str, Any]] = []
        for message in messages:
            if message.role == "tool":
                rendered.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": result.tool_call_id,
                                "content": result.content,
                                "is_error": result.is_error,
                            }
                            for result in message.tool_results
                        ],
                    }
                )
                continue

            if message.role == "assistant" and message.tool_calls:
                blocks: list[dict[str, Any]] = []
                if message.content:
                    blocks.append({"type": "text", "text": message.content})
                blocks.extend(
                    {
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": call.arguments,
                    }
                for call in message.tool_calls
                )
                rendered.append({"role": "assistant", "content": blocks})
                continue

            if not message.content:
                continue
            rendered.append({"role": message.role, "content": message.content})
        return rendered

    @staticmethod
    def _render_tools(request: CompletionRequest) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            }
            for tool in request.tools
        ]

    # --- Interface ---------------------------------------------------------

    async def complete(
        self, request: CompletionRequest, *, model: str | None = None
    ) -> Completion:
        chosen = model or self.default_model
        system = request.system or ""
        if request.json_mode:
            system = f"{system}\n\n{_JSON_INSTRUCTION}".strip()

        kwargs: dict[str, Any] = {
            "model": chosen,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "messages": self._render_messages(request.messages),
        }
        if system:
            kwargs["system"] = system
        if request.tools:
            kwargs["tools"] = self._render_tools(request)
        if request.stop:
            kwargs["stop_sequences"] = request.stop

        started = time.perf_counter()
        try:
            response = await self._client.messages.create(**kwargs)
        except anthropic.APIStatusError as exc:
            status = exc.status_code
            # A 4xx other than 429 means we sent something wrong, and retrying
            # will not help — report it as a bad request, not an outage.
            if status == 429:
                raise LLMError(
                    "Anthropic rate limit reached.", code="llm_rate_limited"
                ) from exc
            if status >= 500:
                raise LLMError(
                    f"Anthropic returned a server error ({status}).", code="llm_upstream_error"
                ) from exc
            raise LLMContentError(
                f"Anthropic rejected the request ({status}).", code="llm_request_rejected"
            ) from exc
        except anthropic.APIError as exc:
            raise LLMError("Could not reach the Anthropic API.") from exc
        latency_ms = int((time.perf_counter() - started) * 1000)

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                arguments = block.input if isinstance(block.input, dict) else {}
                tool_calls.append(ToolCall(id=block.id, name=block.name, arguments=arguments))

        usage = Usage(
            prompt_tokens=response.usage.input_tokens,
            completion_tokens=response.usage.output_tokens,
            cached_tokens=getattr(response.usage, "cache_read_input_tokens", 0) or 0,
        )
        return Completion(
            content="".join(text_parts).strip(),
            tool_calls=tool_calls,
            usage=usage,
            model=chosen,
            provider=self.name,
            latency_ms=latency_ms,
            stop_reason=response.stop_reason,
        )

    async def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        # Anthropic serves no embedding model; semantic search uses the
        # OpenAI-compatible provider even when chat runs on Claude.
        raise LLMError(
            "The Anthropic provider does not serve embeddings; configure "
            "EMBEDDING_PROVIDER=openai_compat.",
            code="embeddings_unsupported",
        )

    async def health(self) -> bool:
        try:
            await self._client.messages.create(
                model=self.default_model,
                max_tokens=1,
                messages=[{"role": "user", "content": "ping"}],
            )
        except anthropic.APIError:
            return False
        return True

    async def aclose(self) -> None:
        await self._client.close()


def parse_json_response(content: str) -> dict[str, Any]:
    """Pull a JSON object out of a model response.

    Models wrap JSON in prose or fences despite instructions, so fall back to
    the outermost brace pair before giving up.
    """
    text = content.strip()
    if text.startswith("```"):
        text = text.split("```")[1] if "```" in text[3:] else text.lstrip("`")
        text = text.removeprefix("json").strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise LLMContentError("The model did not return JSON.") from None
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMContentError("The model returned malformed JSON.") from exc
    if not isinstance(parsed, dict):
        raise LLMContentError("Expected a JSON object from the model.")
    return parsed
