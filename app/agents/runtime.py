"""The agent loop: model, tools, model again, until there is an answer.

One implementation serves the buyer assistant, the lead qualifier and the
document extractor. Each agent differs only in its prompt, its tool set and
its stopping conditions, so the loop — with its iteration cap, error recovery
and provenance collection — is written once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.agents.tools.registry import Citation, ToolContext, ToolRegistry
from app.core.config import settings
from app.core.logging import get_logger
from app.llm.gateway import CallContext, LLMGateway
from app.llm.types import (
    Completion,
    CompletionRequest,
    Message,
    ToolCall,
    ToolResult,
    Usage,
)

logger = get_logger(__name__)


@dataclass(slots=True)
class ToolInvocation:
    """A record of one tool run, kept for debugging and evaluation."""

    name: str
    arguments: dict[str, Any]
    succeeded: bool
    summary: str
    data: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arguments": self.arguments,
            "succeeded": self.succeeded,
            "summary": self.summary[:500],
        }


@dataclass(slots=True)
class AgentTurn:
    """The outcome of one user turn."""

    content: str
    citations: list[Citation] = field(default_factory=list)
    invocations: list[ToolInvocation] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    iterations: int = 0
    model: str = ""
    provider: str = ""
    latency_ms: int = 0
    stop_reason: str | None = None
    hit_iteration_cap: bool = False

    def tool_data(self, name: str) -> list[Any]:
        """Structured results from a named tool, for the API response."""
        return [i.data for i in self.invocations if i.name == name and i.data is not None]

    @property
    def used_tools(self) -> list[str]:
        return [i.name for i in self.invocations]


class AgentRunner:
    """Drives one agent: a system prompt, a tool registry and a model."""

    def __init__(
        self,
        gateway: LLMGateway,
        registry: ToolRegistry,
        *,
        system_prompt: str,
        max_iterations: int | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        model: str | None = None,
    ) -> None:
        self.gateway = gateway
        self.registry = registry
        self.system_prompt = system_prompt
        self.max_iterations = max_iterations or settings.llm_max_tool_iterations
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.model = model

    async def run(
        self,
        messages: list[Message],
        *,
        tool_context: ToolContext,
        call_context: CallContext,
        system_suffix: str | None = None,
    ) -> AgentTurn:
        """Run until the model answers without asking for another tool.

        ``messages`` is the conversation so far and is not mutated; the loop
        builds on a copy so a caller can retry a turn cleanly.
        """
        working: list[Message] = list(messages)
        system = self.system_prompt
        if system_suffix:
            system = f"{system}\n\n{system_suffix}"

        turn = AgentTurn(content="")
        specs = self.registry.specs()

        for iteration in range(1, self.max_iterations + 1):
            call_context.tool_iterations = iteration - 1
            completion = await self.gateway.complete(
                CompletionRequest(
                    messages=working,
                    system=system,
                    tools=specs,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                ),
                context=call_context,
                model=self.model,
            )
            turn.usage = turn.usage + completion.usage
            turn.latency_ms += completion.latency_ms
            turn.model = completion.model
            turn.provider = completion.provider
            turn.stop_reason = completion.stop_reason
            turn.iterations = iteration

            if not completion.wants_tools:
                turn.content = completion.content
                return turn

            working.append(Message.assistant(completion.content, completion.tool_calls))
            results = await self._run_tools(completion.tool_calls, tool_context, turn)
            working.append(Message.tool(results))

            # Keep any prose the model emitted alongside its tool calls, so a
            # turn that ends at the cap still has something to say.
            if completion.content:
                turn.content = completion.content

        turn.hit_iteration_cap = True
        logger.warning(
            "agent.iteration_cap_reached",
            cap=self.max_iterations,
            tools_used=turn.used_tools,
        )
        if not turn.content:
            turn.content = await self._forced_answer(working, system, call_context, turn)
        return turn

    async def _run_tools(
        self,
        calls: list[ToolCall],
        tool_context: ToolContext,
        turn: AgentTurn,
    ) -> list[ToolResult]:
        """Execute the requested tools in order.

        Sequential on purpose: these tools read and write the same tenant's
        rows on one session, and a later call often depends on an earlier one
        (book a visit into the slot just checked).
        """
        results: list[ToolResult] = []
        for call in calls:
            tool = self.registry.get(call.name)
            if tool is None:
                # Smaller models invent tool names; naming the real ones is
                # usually enough for them to recover on the next iteration.
                available = ", ".join(self.registry.names)
                results.append(
                    ToolResult(
                        tool_call_id=call.id,
                        name=call.name,
                        content=f"No tool named '{call.name}'. Available tools: {available}.",
                        is_error=True,
                    )
                )
                turn.invocations.append(
                    ToolInvocation(call.name, call.arguments, False, "unknown tool")
                )
                continue

            outcome = await tool.invoke(call.arguments, tool_context)
            results.append(
                ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    content=outcome.content,
                    is_error=outcome.is_error,
                )
            )
            turn.invocations.append(
                ToolInvocation(
                    name=call.name,
                    arguments=call.arguments,
                    succeeded=not outcome.is_error,
                    summary=outcome.content,
                    data=outcome.data,
                )
            )
            turn.citations.extend(outcome.citations)
        return results

    async def _forced_answer(
        self,
        working: list[Message],
        system: str,
        call_context: CallContext,
        turn: AgentTurn,
    ) -> str:
        """Ask once more with no tools, so the user gets a reply either way."""
        try:
            completion: Completion = await self.gateway.complete(
                CompletionRequest(
                    messages=working,
                    system=(
                        f"{system}\n\nAnswer now using only what the tools have already "
                        "returned. Do not request further tools."
                    ),
                    tools=[],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                ),
                context=call_context,
                model=self.model,
            )
        except Exception:
            logger.exception("agent.forced_answer_failed")
            return (
                "I wasn't able to finish looking that up. Could you try rephrasing, "
                "or I can connect you with one of our advisors?"
            )
        turn.usage = turn.usage + completion.usage
        return completion.content
