"""Verify that an answer only asserts what the tools actually returned.

Prompting a model not to invent listings is necessary but demonstrably not
sufficient — a 7B model asked for stock in a city the agency does not cover
will happily describe plausible apartments, complete with reference codes,
without calling a single tool. That is the worst failure this system can
have: a buyer acting on a property that does not exist.

So grounding is checked mechanically after the fact. Reference codes in the
answer must have come from a tool result, and an answer that describes
listings at all must have retrieved some. A failed check is retried once with
an explicit correction, and refused if it fails again.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.agents.runtime import AgentTurn
from app.core.logging import get_logger

logger = get_logger(__name__)

# Listing references look like PNQ-001, NOI-12, PNQ-R01.
REFERENCE_PATTERN = re.compile(r"\b[A-Z]{2,5}-[A-Z0-9]{1,8}\b")

# Tools that put real listing facts into the context. ``price_guidance`` returns
# aggregates rather than individual listings, but those aggregates are computed
# from real rows, so an answer quoting them is as supported as one quoting a
# search result.
RETRIEVAL_TOOLS = frozenset(
    {"search_listings", "get_listing_details", "compare_listings", "price_guidance"}
)

# Tools that compute figures. An answer quoting a loan amount after calling
# one of these is grounded even though it retrieved no listing — the number
# came from arithmetic, not from imagination.
CALCULATION_TOOLS = frozenset({"calculate_emi", "estimate_budget"})

# Phrases asserting that specific stock exists. Checked only when the turn
# retrieved nothing.
_STOCK_CLAIM_PATTERNS = (
    re.compile(
        r"\b(?:here are|i found|we have|i have)\b.{0,40}\b"
        r"(?:listing|propert|option|home|flat|apartment|villa|unit)",
        re.I,
    ),
    re.compile(r"\b\d+\s*(?:bhk|bedroom)\b.{0,60}\b(?:₹|rs\.?|lakh|crore)", re.I),
)

# A bare price, which is only suspicious when nothing computed or retrieved it.
_BARE_PRICE_PATTERN = re.compile(r"\b(?:₹|rs\.?)\s?[\d,.]+\s*(?:lakh|crore|cr\b)", re.I)


@dataclass(slots=True)
class GroundingVerdict:
    grounded: bool
    reason: str | None = None
    unsupported_refs: list[str] = field(default_factory=list)

    @property
    def correction(self) -> str:
        """The instruction sent back to the model on a retry."""
        if self.unsupported_refs:
            refs = ", ".join(self.unsupported_refs)
            return (
                f"Your previous reply referred to {refs}, which no tool returned. "
                "Those listings may not exist. Rewrite your reply using only "
                "listings returned by a tool in this conversation. If you have not "
                "searched, call search_listings now."
            )
        return (
            "Your previous reply described properties without retrieving any. "
            "Call search_listings to get real listings, and describe only those. "
            "If nothing matches, say so plainly instead of giving examples."
        )


def supported_references(turn: AgentTurn) -> set[str]:
    """Reference codes this turn is entitled to mention."""
    return {c.ref for c in turn.citations if c.kind == "listing"}


def check_grounding(
    turn: AgentTurn, *, known_references: set[str] | None = None
) -> GroundingVerdict:
    """Decide whether ``turn.content`` is supported by its tool results.

    ``known_references`` carries codes cited earlier in the same conversation,
    so a follow-up question about a listing already retrieved is not flagged.
    """
    answer = turn.content or ""
    if not answer.strip():
        return GroundingVerdict(grounded=True)

    allowed = supported_references(turn) | (known_references or set())
    mentioned = set(REFERENCE_PATTERN.findall(answer))

    # Codes the answer invented, or borrowed from somewhere other than a tool.
    unsupported = sorted(mentioned - allowed)
    if unsupported:
        return GroundingVerdict(
            grounded=False,
            reason="answer cites references no tool returned",
            unsupported_refs=unsupported,
        )

    retrieved = any(name in RETRIEVAL_TOOLS for name in turn.used_tools)
    if retrieved or allowed:
        return GroundingVerdict(grounded=True)

    # Nothing was retrieved and nothing was cited earlier, so any concrete
    # description of stock is necessarily invented.
    for pattern in _STOCK_CLAIM_PATTERNS:
        if pattern.search(answer):
            return GroundingVerdict(
                grounded=False,
                reason="describes listings without retrieval",
            )

    calculated = any(name in CALCULATION_TOOLS for name in turn.used_tools)
    if not calculated and _BARE_PRICE_PATTERN.search(answer):
        return GroundingVerdict(
            grounded=False,
            reason="quotes a price without retrieving or computing it",
        )

    return GroundingVerdict(grounded=True)


REFUSAL = (
    "I don't want to guess on something this important. I couldn't retrieve "
    "listings matching that from our catalogue, so rather than describe "
    "properties I can't verify, let me connect you with one of our advisors — "
    "or tell me a different area or budget and I'll search again."
)
