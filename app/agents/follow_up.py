"""Drafts the follow-up message a human will send to a lead.

The smallest agent in this codebase, and a deliberately narrow one: it reads
the catalogue, writes nothing, and its output is a few sentences of WhatsApp
prose rather than an action. A human or a scheduled job sends it.

Two guards sit around it, and the order matters. Consent is checked before the
model is called at all, because there is no point drafting — or paying for — a
message that may not be sent. Grounding is checked after, because a follow-up
that mentions a listing the agency does not have is worse than no follow-up.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.agents.grounding import check_grounding
from app.agents.prompts import follow_up_prompt
from app.agents.runtime import AgentRunner, AgentTurn
from app.agents.tools.property_tools import GetListingTool, SearchListingsTool
from app.agents.tools.registry import ToolContext, ToolRegistry
from app.core.logging import get_logger
from app.llm.gateway import CallContext, LLMGateway
from app.llm.types import Message
from app.models import Lead, Organization
from app.services.finance import format_inr

logger = get_logger(__name__)

DEFAULT_INSTRUCTION = (
    "Draft the next follow-up message to this enquirer. Search for listings that "
    "match what they told us, and mention one or two by reference code."
)


@dataclass(slots=True)
class FollowUpDraft:
    """What came back. ``message`` is empty when nothing may be sent."""

    message: str
    grounded: bool = True
    blocked_reason: str | None = None
    turn: AgentTurn | None = None
    citations: list = field(default_factory=list)

    @property
    def sendable(self) -> bool:
        return bool(self.message.strip()) and self.grounded and self.blocked_reason is None


def follow_up_tool_registry(gateway: LLMGateway) -> ToolRegistry:
    """Read-only. A drafter that could book or record anything would be a
    second qualifier, and this one runs unattended."""
    return ToolRegistry([SearchListingsTool(gateway), GetListingTool()])


def build_follow_up_drafter(
    gateway: LLMGateway,
    organization: Organization,
    *,
    max_iterations: int | None = None,
) -> AgentRunner:
    return AgentRunner(
        gateway=gateway,
        registry=follow_up_tool_registry(gateway),
        system_prompt=follow_up_prompt(organization.name),
        max_iterations=max_iterations,
        # Higher than the conversational agents: this is the one place where
        # the wording should not read like a template, and every fact in it
        # still comes from a tool.
        temperature=0.6,
        # A WhatsApp message. Anything longer is a mistake, so make it one the
        # model cannot easily commit.
        max_tokens=400,
    )


def lead_brief(lead: Lead) -> str:
    """The facts the message may draw on, as a system suffix.

    Passed as context rather than fetched by a tool because it is one row we
    already have, and a tool call the model might skip is a worse way to
    deliver information it must not get wrong.
    """
    known: list[str] = []
    if lead.full_name:
        known.append(f"name: {lead.full_name}")
    if lead.budget_max:
        known.append(
            f"budget: {format_inr(lead.budget_min)}-{format_inr(lead.budget_max)}"
            if lead.budget_min
            else f"budget: up to {format_inr(lead.budget_max)}"
        )
    if lead.bedrooms_min:
        known.append(f"bedrooms: {lead.bedrooms_min}+")
    if lead.preferred_localities:
        known.append("localities: " + ", ".join(lead.preferred_localities))
    elif lead.preferred_cities:
        known.append("cities: " + ", ".join(lead.preferred_cities))
    if lead.property_types:
        known.append("types: " + ", ".join(lead.property_types))
    if lead.timeline_months is not None:
        known.append(f"timeline: {lead.timeline_months} months")

    return "\n".join(
        [
            "What we know about this enquirer:",
            "  " + ("; ".join(known) if known else "very little — keep it general"),
            f"Lead temperature: {lead.temperature}.",
            "Write to them by name only if a name is listed above.",
        ]
    )


async def draft_follow_up(
    agent: AgentRunner,
    lead: Lead,
    *,
    tool_context: ToolContext,
    call_context: CallContext,
    instruction: str | None = None,
    known_references: set[str] | None = None,
) -> FollowUpDraft:
    """Draft one follow-up, or explain why none may be sent."""
    if not lead.is_contactable:
        reason = "do_not_disturb" if lead.do_not_disturb else "no consent on record"
        logger.info("follow_up.blocked", lead_id=str(lead.id), reason=reason)
        return FollowUpDraft(message="", blocked_reason=reason)

    messages = [Message.user(instruction or DEFAULT_INSTRUCTION)]
    turn = await agent.run(
        messages,
        tool_context=tool_context,
        call_context=call_context,
        system_suffix=lead_brief(lead),
    )
    verdict = check_grounding(turn, known_references=known_references)

    if not verdict.grounded:
        logger.warning(
            "follow_up.ungrounded_draft",
            lead_id=str(lead.id),
            reason=verdict.reason,
            unsupported_refs=verdict.unsupported_refs,
        )
        retry = await agent.run(
            [*messages, Message.assistant(turn.content), Message.user(verdict.correction)],
            tool_context=tool_context,
            call_context=call_context,
            system_suffix=lead_brief(lead),
        )
        retry.usage = retry.usage + turn.usage
        retry.invocations = [*turn.invocations, *retry.invocations]
        retry.citations = [*turn.citations, *retry.citations]
        turn = retry
        verdict = check_grounding(turn, known_references=known_references)

    if not verdict.grounded:
        # No refusal text: nobody is waiting on this reply. An empty draft
        # means a human writes it, which is the correct outcome.
        logger.error("follow_up.ungrounded_after_retry", lead_id=str(lead.id))
        return FollowUpDraft(message="", grounded=False, turn=turn)

    return FollowUpDraft(
        message=turn.content.strip(),
        grounded=True,
        turn=turn,
        citations=[c for c in turn.citations if c.kind == "listing"],
    )
