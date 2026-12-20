"""Provider-neutral request and response shapes.

Anthropic and the OpenAI-compatible servers (vLLM, Ollama, TGI) disagree on
message shape, tool schema and token accounting. Everything above this module
speaks these types, so swapping a self-hosted Llama in for Claude is a config
change rather than a rewrite.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(slots=True)
class ToolCall:
    """A model's request to run one tool."""

    id: str
    name: str
    arguments: dict[str, Any]

    @classmethod
    def from_json_arguments(cls, call_id: str, name: str, raw: str | None) -> ToolCall:
        """Parse the JSON-string arguments the OpenAI wire format uses.

        Small models emit malformed JSON often enough that this must not
        raise; an empty argument dict surfaces as a tool validation error,
        which the loop can feed back to the model as a correctable mistake.
        """
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {}
        return cls(id=call_id, name=name, arguments=parsed if isinstance(parsed, dict) else {})


@dataclass(slots=True)
class ToolResult:
    tool_call_id: str
    name: str
    content: str
    is_error: bool = False


@dataclass(slots=True)
class Message:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)

    @classmethod
    def user(cls, content: str) -> Message:
        return cls(role="user", content=content)

    @classmethod
    def assistant(cls, content: str, tool_calls: list[ToolCall] | None = None) -> Message:
        return cls(role="assistant", content=content, tool_calls=tool_calls or [])

    @classmethod
    def tool(cls, results: list[ToolResult]) -> Message:
        return cls(role="tool", tool_results=results)


@dataclass(slots=True)
class ToolSpec:
    """A tool as advertised to the model."""

    name: str
    description: str
    # JSON Schema for the arguments object.
    parameters: dict[str, Any]


@dataclass(slots=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
        )


@dataclass(slots=True)
class Completion:
    """One model response."""

    content: str
    tool_calls: list[ToolCall]
    usage: Usage
    model: str
    provider: str
    latency_ms: int
    stop_reason: str | None = None
    raw: dict[str, Any] | None = None

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


@dataclass(slots=True)
class CompletionRequest:
    messages: list[Message]
    system: str | None = None
    tools: list[ToolSpec] = field(default_factory=list)
    temperature: float = 0.2
    max_tokens: int = 2048
    # Ask for a JSON object back. Anthropic has no such flag, so the provider
    # emulates it by instructing the model; OpenAI-compatible servers use
    # response_format.
    json_mode: bool = False
    stop: list[str] = field(default_factory=list)
