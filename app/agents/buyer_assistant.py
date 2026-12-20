"""The buyer-facing assistant.

Answers questions about the catalogue in plain language, with every factual
claim traceable to a tool result. Assembled here rather than inline at the API
layer so the same agent can be driven from web chat, WhatsApp or an eval
harness without duplicating its configuration.
"""

from __future__ import annotations

from app.agents.grounding import REFUSAL, GroundingVerdict, check_grounding
from app.agents.prompts import buyer_assistant_prompt
from app.agents.runtime import AgentRunner, AgentTurn
from app.agents.tools.property_tools import (
    AffordabilityTool,
    CompareListingsTool,
    EmiTool,
    GetListingTool,
    SearchListingsTool,
)
from app.agents.tools.registry import ToolContext, ToolRegistry
from app.core.logging import get_logger
from app.llm.gateway import CallContext, LLMGateway
from app.llm.types import Message
from app.models import Organization

logger = get_logger(__name__)


def buyer_tool_registry(gateway: LLMGateway) -> ToolRegistry:
    """Read-only tools: the buyer assistant must not change any state.

    Booking a visit and recording a requirement belong to the qualifier agent,
    which runs with an identified lead and a consent record.
    """
    return ToolRegistry(
        [
            SearchListingsTool(gateway),
            GetListingTool(),
            CompareListingsTool(),
            EmiTool(),
            AffordabilityTool(),
        ]
    )


def build_buyer_assistant(
    gateway: LLMGateway,
    organization: Organization,
    *,
    max_iterations: int | None = None,
) -> AgentRunner:
    return AgentRunner(
        gateway=gateway,
        registry=buyer_tool_registry(gateway),
        system_prompt=buyer_assistant_prompt(
            organization.name, organization.primary_city
        ),
        max_iterations=max_iterations,
        # Low but not zero: the wording should vary between buyers, the facts
        # should not — and the facts come from tools, not from sampling.
        temperature=0.3,
        max_tokens=1200,
    )


async def run_grounded(
    agent: AgentRunner,
    messages: list[Message],
    *,
    tool_context: ToolContext,
    call_context: CallContext,
    known_references: set[str] | None = None,
) -> tuple[AgentTurn, GroundingVerdict]:
    """Run a buyer turn and refuse to return an ungrounded answer.

    One retry, with the specific problem stated back to the model — that
    recovers most cases, because the model usually just skipped the search.
    If the retry is still ungrounded the answer is replaced outright: showing
    a buyer invented listings is worse than admitting we cannot help.
    """
    turn = await agent.run(
        messages, tool_context=tool_context, call_context=call_context
    )
    verdict = check_grounding(turn, known_references=known_references)
    if verdict.grounded:
        return turn, verdict

    logger.warning(
        "assistant.ungrounded_answer",
        reason=verdict.reason,
        unsupported_refs=verdict.unsupported_refs,
        tools_used=turn.used_tools,
        attempt=1,
    )

    retry_messages = [
        *messages,
        Message.assistant(turn.content),
        Message.user(verdict.correction),
    ]
    retry = await agent.run(
        retry_messages, tool_context=tool_context, call_context=call_context
    )
    # Carry forward the first attempt's cost; both calls were paid for.
    retry.usage = retry.usage + turn.usage
    retry.invocations = [*turn.invocations, *retry.invocations]
    retry.citations = [*turn.citations, *retry.citations]

    retry_verdict = check_grounding(retry, known_references=known_references)
    if retry_verdict.grounded:
        return retry, retry_verdict

    logger.error(
        "assistant.ungrounded_after_retry",
        reason=retry_verdict.reason,
        unsupported_refs=retry_verdict.unsupported_refs,
    )
    retry.content = REFUSAL
    retry.citations = []
    return retry, retry_verdict
