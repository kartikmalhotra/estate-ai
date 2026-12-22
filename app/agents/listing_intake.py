"""The owner-side intake agent.

Takes down a property from the person who owns it and leaves a draft listing
for a colleague to verify. It is the mirror of the buyer assistant: the buyer
assistant reads the catalogue and may not write to it, this one writes to the
catalogue and may not publish.

Grounding applies because the agent quotes the agency's own asking prices back
to an owner deciding what to ask for theirs. An invented comparable is as
damaging here as an invented listing is to a buyer.
"""

from __future__ import annotations

from app.agents.grounding import GroundingVerdict, check_grounding
from app.agents.prompts import listing_intake_prompt
from app.agents.runtime import AgentRunner, AgentTurn
from app.agents.tools.lead_tools import HandoffTool
from app.agents.tools.listing_tools import (
    DraftListingTool,
    PriceGuidanceTool,
    UpdateDraftListingTool,
)
from app.agents.tools.registry import ToolContext, ToolRegistry
from app.core.logging import get_logger
from app.llm.gateway import CallContext, LLMGateway
from app.llm.types import Message
from app.models import Organization

logger = get_logger(__name__)

# Said to an owner rather than a buyer, so it offers a colleague instead of a
# different search.
REFUSAL = (
    "I'd rather not quote a figure I can't back up. Let me have a colleague look at "
    "what comparable properties in your area are actually achieving and come back to "
    "you — in the meantime, tell me more about the property and I'll get it recorded."
)


def intake_tool_registry() -> ToolRegistry:
    """Write tools for the catalogue, plus the read that justifies a price claim.

    Deliberately excludes ``search_listings``: an owner has no business being
    shown other owners' stock, and the comparison they do need is the
    distribution ``price_guidance`` returns.
    """
    return ToolRegistry(
        [
            DraftListingTool(),
            UpdateDraftListingTool(),
            PriceGuidanceTool(),
            HandoffTool(),
        ]
    )


def build_listing_intake(
    gateway: LLMGateway,
    organization: Organization,
    *,
    max_iterations: int | None = None,
) -> AgentRunner:
    return AgentRunner(
        gateway=gateway,
        registry=intake_tool_registry(),
        system_prompt=listing_intake_prompt(organization.name, organization.primary_city),
        max_iterations=max_iterations,
        # Lower than the buyer assistant: this is form-filling with manners, and
        # the only numbers it may utter come from a tool.
        temperature=0.2,
        max_tokens=900,
    )


async def run_intake_turn(
    agent: AgentRunner,
    messages: list[Message],
    *,
    tool_context: ToolContext,
    call_context: CallContext,
    known_references: set[str] | None = None,
) -> tuple[AgentTurn, GroundingVerdict]:
    """One intake turn, refusing an answer whose figures no tool produced."""
    turn = await agent.run(messages, tool_context=tool_context, call_context=call_context)
    verdict = check_grounding(turn, known_references=known_references)
    if verdict.grounded:
        return turn, verdict

    logger.warning(
        "intake.ungrounded_answer",
        reason=verdict.reason,
        unsupported_refs=verdict.unsupported_refs,
        tools_used=turn.used_tools,
    )
    retry = await agent.run(
        [*messages, Message.assistant(turn.content), Message.user(verdict.correction)],
        tool_context=tool_context,
        call_context=call_context,
    )
    # Both calls were paid for, and the draft may have been written by either.
    retry.usage = retry.usage + turn.usage
    retry.invocations = [*turn.invocations, *retry.invocations]
    retry.citations = [*turn.citations, *retry.citations]

    retry_verdict = check_grounding(retry, known_references=known_references)
    if not retry_verdict.grounded:
        logger.error("intake.ungrounded_after_retry", reason=retry_verdict.reason)
        retry.content = REFUSAL
    return retry, retry_verdict


def draft_from_turn(turn: AgentTurn) -> dict | None:
    """The draft this turn created or changed, for the API response.

    The last write wins: a turn that creates a draft and then corrects it has
    two invocations, and only the later state is true.
    """
    for invocation in reversed(turn.invocations):
        if (
            invocation.name in {"draft_listing", "update_draft_listing"}
            and invocation.succeeded
            and isinstance(invocation.data, dict)
            and invocation.data.get("draft")
        ):
            return dict(invocation.data)
    return None
