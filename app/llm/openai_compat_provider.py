"""Any OpenAI-compatible chat server: vLLM, Ollama, TGI, llama.cpp, LM Studio.

Targeting the shared wire protocol rather than a specific runtime is what lets
the same deployment run a self-hosted Llama or Qwen behind vLLM in production
and Ollama on a laptop in development.
"""

from __future__ import annotations

import json
import time
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import settings
from app.core.errors import LLMContentError, LLMError
from app.llm.base import LLMProvider
from app.llm.types import Completion, CompletionRequest, ToolCall, Usage


class OpenAICompatProvider(LLMProvider):
    name = "openai_compat"

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self._base_url = (base_url or settings.openai_compat_base_url).rstrip("/")
        self.default_model = model or settings.openai_compat_model
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(settings.llm_timeout_seconds, connect=10.0),
            headers={
                "Authorization": f"Bearer {api_key or settings.openai_compat_api_key}",
                "Content-Type": "application/json",
            },
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=8),
        )

    # --- Wire format -------------------------------------------------------

    @staticmethod
    def _render_messages(request: CompletionRequest) -> list[dict[str, Any]]:
        rendered: list[dict[str, Any]] = []
        if request.system:
            rendered.append({"role": "system", "content": request.system})

        for message in request.messages:
            if message.role == "tool":
                # Each result is its own message keyed by tool_call_id.
                rendered.extend(
                    {
                        "role": "tool",
                        "tool_call_id": result.tool_call_id,
                        "name": result.name,
                        "content": result.content,
                    }
                    for result in message.tool_results
                )
                continue

            if message.role == "assistant" and message.tool_calls:
                rendered.append(
                    {
                        "role": "assistant",
                        "content": message.content or None,
                        "tool_calls": [
                            {
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": json.dumps(call.arguments),
                                },
                            }
                            for call in message.tool_calls
                        ],
                    }
                )
                continue

            if not message.content:
                continue
            rendered.append({"role": message.role, "content": message.content})
        return rendered

    @staticmethod
    def _render_tools(request: CompletionRequest) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in request.tools
        ]

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """POST with bounded retries on transport faults and 5xx.

        Every failure leaves here as an ``LLMError`` or ``LLMContentError``.
        Tenacity's own ``RetryError`` must not escape: callers branch on our
        error taxonomy to decide whether to fall back to another provider, and
        an unrecognised exception type would bypass that entirely.
        """
        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(settings.llm_max_retries + 1),
                wait=wait_exponential(multiplier=0.5, max=6),
                retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)),
                reraise=False,
            ):
                with attempt:
                    try:
                        response = await self._client.post(path, json=payload)
                        response.raise_for_status()
                    except httpx.HTTPStatusError as exc:
                        # Only retry if the server is at fault; a 400 means our
                        # payload is wrong and will be wrong again next time.
                        if exc.response.status_code < 500:
                            raise LLMContentError(
                                f"The model server rejected the request "
                                f"({exc.response.status_code}): "
                                f"{exc.response.text[:200]}",
                                code="llm_request_rejected",
                            ) from exc
                        raise
                    try:
                        return response.json()
                    except json.JSONDecodeError as exc:
                        raise LLMContentError(
                            "The model server returned a non-JSON body."
                        ) from exc
        except RetryError as exc:
            cause = exc.last_attempt.exception() if exc.last_attempt else None
            detail = f"{type(cause).__name__}: {cause}" if cause else "unknown"
            raise LLMError(
                f"The model server at {self._base_url} did not respond "
                f"after {settings.llm_max_retries + 1} attempts ({detail}).",
                code="llm_unreachable",
            ) from exc

        # AsyncRetrying always either returns, raises or exhausts; this guards
        # against a future tenacity change leaving the loop without a value.
        raise LLMError(
            f"Could not reach the model server at {self._base_url}.",
            code="llm_unreachable",
        )

    # --- Interface ---------------------------------------------------------

    async def complete(
        self, request: CompletionRequest, *, model: str | None = None
    ) -> Completion:
        chosen = model or self.default_model
        payload: dict[str, Any] = {
            "model": chosen,
            "messages": self._render_messages(request),
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": False,
        }
        if request.tools:
            payload["tools"] = self._render_tools(request)
            payload["tool_choice"] = "auto"
        if request.json_mode and not request.tools:
            # Constrained decoding and tool calling are mutually exclusive on
            # most servers, so only ask for JSON when no tools are offered.
            payload["response_format"] = {"type": "json_object"}
        if request.stop:
            payload["stop"] = request.stop

        started = time.perf_counter()
        body = await self._post("/chat/completions", payload)
        latency_ms = int((time.perf_counter() - started) * 1000)

        choices = body.get("choices") or []
        if not choices:
            raise LLMContentError("The model server returned no choices.")
        message = choices[0].get("message") or {}

        tool_calls = [
            ToolCall.from_json_arguments(
                call.get("id") or f"call_{index}",
                (call.get("function") or {}).get("name", ""),
                (call.get("function") or {}).get("arguments"),
            )
            for index, call in enumerate(message.get("tool_calls") or [])
        ]

        raw_usage = body.get("usage") or {}
        usage = Usage(
            prompt_tokens=int(raw_usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(raw_usage.get("completion_tokens", 0) or 0),
            cached_tokens=int(
                (raw_usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
            ),
        )
        return Completion(
            content=(message.get("content") or "").strip(),
            tool_calls=tool_calls,
            usage=usage,
            model=body.get("model", chosen),
            provider=self.name,
            latency_ms=latency_ms,
            stop_reason=choices[0].get("finish_reason"),
        )

    async def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        if not texts:
            return []
        body = await self._post(
            "/embeddings",
            {"model": model or settings.embedding_model, "input": texts},
        )
        rows = body.get("data") or []
        if len(rows) != len(texts):
            raise LLMContentError(
                f"Expected {len(texts)} embeddings, received {len(rows)}."
            )
        # Some servers return out of order; sort by the index they echo back.
        ordered = sorted(rows, key=lambda row: row.get("index", 0))
        return [list(row.get("embedding") or []) for row in ordered]

    async def health(self) -> bool:
        try:
            response = await self._client.get("/models", timeout=5.0)
        except httpx.HTTPError:
            return False
        return response.status_code < 500

    async def aclose(self) -> None:
        await self._client.aclose()
