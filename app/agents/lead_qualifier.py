"""The lead qualifier and site-visit booker.

Runs against an identified lead on whichever channel the enquiry arrived
through. It can read the catalogue like the buyer assistant, and additionally
record what it learns, check real agent availability and book a visit.

Grounding applies here too: an agent that can book appointments must not be
able to describe listings that do not exist.
"""

from __future__ import annotations

from app.agents.grounding import REFUSAL, GroundingVerdict, check_grounding
from app.agents.prompts import lead_qualifier_prompt
from app.agents.runtime import AgentRunner, AgentTurn
from app.agents.tools.lead_tools import (
    BookVisitTool,
    CheckVisitSlotsTool,
    HandoffTool,
    UpcomingVisitsTool,
    UpdateLeadRequirementTool,
)
from app.agents.tools.property_tools import (
    EmiTool,
    GetListingTool,
    SearchListingsTool,
)
from app.agents.tools.registry import ToolContext, ToolRegistry
from app.core.logging import get_logger
from app.llm.gateway import CallContext, LLMGateway
from app.llm.types import Message
from app.models import Lead, Organization

logger = get_logger(__name__)


def qualifier_tool_registry(gateway: LLMGateway) -> ToolRegistry:
    return ToolRegistry(
        [
            UpdateLeadRequirementTool(),
            SearchListingsTool(gateway),
            GetListingTool(),
            EmiTool(),
            CheckVisitSlotsTool(),
            BookVisitTool(),
            UpcomingVisitsTool(),
            HandoffTool(),
        ]
    )


def build_lead_qualifier(
    gateway: LLMGateway,
    organization: Organization,
    *,
    max_iterations: int | None = None,
) -> AgentRunner:
    return AgentRunner(
        gateway=gateway,
        registry=qualifier_tool_registry(gateway),
        system_prompt=lead_qualifier_prompt(organization.name, organization.primary_city),
        max_iterations=max_iterations,
        temperature=0.3,
        max_tokens=900,
    )


def lead_context_suffix(lead: Lead) -> str:
    """Tell the model what is already known, so it stops re-asking.

    Without this a conversational qualifier asks for the budget it was given
    two turns ago, which is the single most irritating failure of these
    systems.
    """
    known: list[str] = []
    if lead.full_name:
        known.append(f"name: {lead.full_name}")
    if lead.budget_max:
        budget = (
            f"₹{lead.budget_min:,.0f}-₹{lead.budget_max:,.0f}"
            if lead.budget_min
            else f"up to ₹{lead.budget_max:,.0f}"
        )
        known.append(f"budget: {budget}")
    if lead.preferred_localities:
        known.append("localities: " + ", ".join(lead.preferred_localities))
    elif lead.preferred_cities:
        known.append("cities: " + ", ".join(lead.preferred_cities))
    if lead.bedrooms_min:
        known.append(f"bedrooms: {lead.bedrooms_min}+")
    if lead.timeline_months is not None:
        known.append(f"timeline: {lead.timeline_months} months")
    if lead.property_types:
        known.append("types: " + ", ".join(lead.property_types))
    known.append(
        "consent to contact: " + ("given" if lead.consent_to_contact else "NOT given")
    )

    from app.agents.tools.lead_tools import _missing_signals

    missing = _missing_signals(lead)
    lines = [
        "Already known about this enquirer — do not ask for these again:",
        "  " + ("; ".join(known) if known else "nothing yet"),
        f"Current lead score: {lead.score}/100 ({lead.temperature}).",
    ]
    if missing:
        lines.append(
            "Still missing, in priority order: " + ", ".join(missing) + ". "
            "Ask for at most one of these this turn."
        )
    return "\n".join(lines)


async def run_qualifier_turn(
    agent: AgentRunner,
    lead: Lead,
    messages: list[Message],
    *,
    tool_context: ToolContext,
    call_context: CallContext,
    known_references: set[str] | None = None,
) -> tuple[AgentTurn, GroundingVerdict]:
    """One qualifier turn, with the same grounding guarantee as the assistant."""
    turn = await agent.run(
        messages,
        tool_context=tool_context,
        call_context=call_context,
        system_suffix=lead_context_suffix(lead),
    )
    verdict = check_grounding(turn, known_references=known_references)
    if verdict.grounded:
        return turn, verdict

    logger.warning(
        "qualifier.ungrounded_answer",
        reason=verdict.reason,
        unsupported_refs=verdict.unsupported_refs,
        lead_id=str(lead.id),
    )
    retry = await agent.run(
        [*messages, Message.assistant(turn.content), Message.user(verdict.correction)],
        tool_context=tool_context,
        call_context=call_context,
        system_suffix=lead_context_suffix(lead),
    )
    retry.usage = retry.usage + turn.usage
    retry.invocations = [*turn.invocations, *retry.invocations]
    retry.citations = [*turn.citations, *retry.citations]

    retry_verdict = check_grounding(retry, known_references=known_references)
    if not retry_verdict.grounded:
        logger.error("qualifier.ungrounded_after_retry", reason=retry_verdict.reason)
        retry.content = REFUSAL
        retry.citations = []
    return retry, retry_verdict
