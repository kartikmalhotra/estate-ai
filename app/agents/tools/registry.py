"""Tool definitions and the registry the agent loop draws from.

A tool is a Pydantic argument model plus an async handler. Deriving the JSON
schema from the model means the schema advertised to the model and the
validation applied to its reply can never drift apart — the failure mode where
a model is told a field is optional and the handler then raises on None.
"""

from __future__ import annotations

import abc
import uuid
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.llm.types import ToolSpec

logger = get_logger(__name__)

ArgsT = TypeVar("ArgsT", bound=BaseModel)


@dataclass(slots=True)
class ToolContext:
    """Everything a tool is allowed to touch.

    Passed explicitly rather than read from globals so a tool can be unit
    tested, and so the tenant it acts for is always visible at the call site.
    """

    db: AsyncSession
    org_id: uuid.UUID
    lead_id: uuid.UUID | None = None
    conversation_id: uuid.UUID | None = None
    user_id: uuid.UUID | None = None
    channel: str = "web"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Citation:
    """A fact's provenance, so an answer can be checked against the database."""

    kind: str
    ref: str
    label: str
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "ref": self.ref, "label": self.label, **self.detail}


@dataclass(slots=True)
class ToolOutcome:
    """What a tool hands back.

    ``content`` is what the model reads. ``data`` is the structured result the
    API returns to the client, so the UI renders real listing records rather
    than re-parsing the model's prose.
    """

    content: str
    data: Any = None
    citations: list[Citation] = field(default_factory=list)
    is_error: bool = False


class Tool(abc.ABC, Generic[ArgsT]):
    """One capability exposed to a model."""

    name: str
    description: str
    args_model: type[ArgsT]
    # Tools that change state are withheld from read-only agents.
    mutates_state: bool = False

    @abc.abstractmethod
    async def run(self, args: ArgsT, ctx: ToolContext) -> ToolOutcome:
        """Execute with already-validated arguments."""

    def spec(self) -> ToolSpec:
        schema = self.args_model.model_json_schema()
        # Providers reject $defs/$ref in tool schemas, so inline them.
        schema = _inline_refs(schema)
        schema.pop("title", None)
        return ToolSpec(name=self.name, description=self.description, parameters=schema)

    async def invoke(self, raw_arguments: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
        """Validate then execute.

        A validation failure is returned as an error outcome rather than
        raised: the loop feeds it back to the model, which can usually correct
        the call itself. Raising would end the turn over a fixable mistake.
        """
        try:
            args = self.args_model.model_validate(raw_arguments)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'argument'}: {err['msg']}"
                for err in exc.errors()[:5]
            )
            logger.info("tool.invalid_arguments", tool=self.name, problems=problems)
            return ToolOutcome(
                content=f"Invalid arguments for {self.name}: {problems}. Correct them and retry.",
                is_error=True,
            )

        try:
            return await self.run(args, ctx)
        except Exception as exc:
            # A tool crash must not take the conversation down with it.
            logger.exception("tool.failed", tool=self.name)
            return ToolOutcome(
                content=(
                    f"The {self.name} tool failed: {type(exc).__name__}. "
                    "Tell the user you could not complete that step."
                ),
                is_error=True,
            )


def _inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve ``$ref`` pointers into the schema body.

    Pydantic emits ``$defs`` for nested models and enums; several tool-calling
    APIs reject schemas containing references.
    """
    defs = schema.pop("$defs", {})
    if not defs:
        return schema

    def resolve(node: Any, depth: int = 0) -> Any:
        if depth > 8:
            return node
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                target = defs.get(ref.split("/")[-1], {})
                overrides = {k: v for k, v in node.items() if k != "$ref"}
                return {**resolve(target, depth + 1), **overrides}
            return {key: resolve(value, depth + 1) for key, value in node.items()}
        if isinstance(node, list):
            return [resolve(item, depth + 1) for item in node]
        return node

    return resolve(schema)


class ToolRegistry:
    """The set of tools offered for one agent turn."""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self) -> list[ToolSpec]:
        return [tool.spec() for tool in self._tools.values()]

    def read_only(self) -> ToolRegistry:
        """A copy with state-changing tools removed."""
        return ToolRegistry([t for t in self._tools.values() if not t.mutates_state])

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def __len__(self) -> int:
        return len(self._tools)
