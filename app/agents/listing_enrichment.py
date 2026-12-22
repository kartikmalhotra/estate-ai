"""Writing the public description for a listing from its own facts.

Not a tool loop. The agent is given one row's facts and asked for prose about
exactly those facts, so there is nothing for it to look up — and the question
"is this grounded?" becomes "does the text claim anything the row does not say?",
which is answerable without another model call.

The checks below are a denylist, and a denylist is a weaker guarantee than the
reference-code check the conversational agents get. It is the right trade here
because the failure is cosmetic copy on an internal draft rather than a buyer
acting on a listing that does not exist — but the output still goes nowhere
near a buyer until it passes.
"""

from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass, field
from typing import Any

from app.agents.prompts import listing_enrichment_prompt
from app.core.logging import get_logger
from app.llm.gateway import CallContext, LLMGateway
from app.llm.types import CompletionRequest, Message, Usage
from app.models import Property
from app.services.finance import format_inr

logger = get_logger(__name__)

# Copy longer than this is not a listing description.
MAX_WORDS = 140

# Things a description may only mention when the row lists them. Matched on a
# leading word boundary, so "mall" does not fire inside "small" while
# "appreciat" still catches "appreciation".
_AMENITY_VOCABULARY = (
    "gym",
    "fitness",
    "swimming pool",
    "pool",
    "clubhouse",
    "club house",
    "lift",
    "elevator",
    "parking",
    "power backup",
    "generator",
    "security",
    "gated",
    "garden",
    "play area",
    "playground",
    "jogging",
    "clubroom",
    "spa",
    "metro",
    "railway station",
    "airport",
    "school",
    "hospital",
    "mall",
    "highway",
    "it park",
    "tech park",
)

# Never permitted, whatever the row says: a description is not the place to
# assert that a property is legally clean, and we are not the authority on it.
_LEGAL_CLAIMS = (
    "rera",
    "clear title",
    "title is clear",
    "clean title",
    "approved",
    "sanctioned",
    "litigation",
    "encumbrance",
    "occupancy certificate",
    "completion certificate",
    "loan eligible",
    "bank approved",
    "registered property",
)

# Nor is it the place to forecast.
_INVESTMENT_CLAIMS = (
    "appreciat",
    "roi",
    "rental yield",
    "guaranteed return",
    "best time to buy",
    "price will rise",
    "capital gain",
    "high demand",
)


@dataclass(slots=True)
class EnrichmentResult:
    """Proposed copy, and whether it may be used."""

    description: str
    accepted: bool = False
    rejected_claims: list[str] = field(default_factory=list)
    attempts: int = 0
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    provider: str = ""
    latency_ms: int = 0


def listing_facts(listing: Property) -> dict[str, Any]:
    """Exactly what the model is allowed to write about.

    Owner name and phone are absent by construction rather than by filtering:
    this dict is built field by field, so a column added to the model later
    cannot leak into a public description by default.
    """
    return {
        "reference": listing.reference_code,
        "property_type": str(listing.property_type).replace("_", " "),
        "listing_type": str(listing.listing_type),
        "city": listing.city,
        "locality": listing.locality,
        "bedrooms": listing.bedrooms or None,
        "bathrooms": listing.bathrooms or None,
        "balconies": listing.balconies,
        "area_sqft": listing.area_sqft,
        "carpet_area_sqft": listing.carpet_area_sqft,
        "floor": listing.floor,
        "total_floors": listing.total_floors,
        "age_years": listing.age_years,
        "furnishing": str(listing.furnishing).replace("_", " "),
        "price": listing.price,
        "price_display": format_inr(listing.price),
        "maintenance_monthly": listing.maintenance_monthly,
        "price_negotiable": listing.price_negotiable,
        "possession_date": (
            listing.possession_date.isoformat() if listing.possession_date else None
        ),
        "amenities": list(listing.amenities or []),
        "proximity": dict(listing.proximity or {}),
        "existing_description": listing.description or None,
    }


def _allowed_terms(listing: Property) -> set[str]:
    terms = {str(a).strip().lower() for a in (listing.amenities or []) if str(a).strip()}
    terms |= {str(k).strip().lower().replace("_", " ") for k in (listing.proximity or {})}
    if listing.balconies:
        terms.add("balcony")
    return terms


@functools.lru_cache(maxsize=256)
def _term_pattern(term: str) -> re.Pattern[str]:
    """``term`` at a word boundary. Deliberately open-ended at the end: the
    stems in these lists are meant to catch their own inflections."""
    return re.compile(r"\b" + re.escape(term))


def _mentions(lowered: str, term: str) -> bool:
    return _term_pattern(term).search(lowered) is not None


def unsupported_claims(text: str, listing: Property) -> list[str]:
    """Phrases in ``text`` that the row does not support.

    Returns the offending phrases so the retry can name them; an empty list
    means the copy only restates facts it was given.
    """
    lowered = text.lower()
    allowed = _allowed_terms(listing)
    problems: list[str] = []

    for term in _AMENITY_VOCABULARY:
        if not _mentions(lowered, term):
            continue
        if any(term in permitted or permitted in term for permitted in allowed):
            continue
        problems.append(term)

    problems.extend(claim for claim in _LEGAL_CLAIMS if _mentions(lowered, claim))
    problems.extend(claim for claim in _INVESTMENT_CLAIMS if _mentions(lowered, claim))

    # A reference code other than this listing's own is always an invention.
    for ref in re.findall(r"\b[A-Z]{2,5}-[A-Z0-9]{1,8}\b", text):
        if ref != listing.reference_code:
            problems.append(ref)

    if len(text.split()) > MAX_WORDS:
        problems.append(f"too long ({len(text.split())} words)")

    # Stable order, no duplicates, so the log and the retry read the same.
    return sorted(set(problems))


async def enrich_listing(
    gateway: LLMGateway,
    listing: Property,
    *,
    org_name: str,
    call_context: CallContext,
    model: str | None = None,
) -> EnrichmentResult:
    """Draft a description for one listing, or come back with nothing.

    One retry naming the specific phrases, then give up — unlike a chat turn,
    nobody is waiting on this, and silently publishing weaker copy is worse
    than leaving the description as it was.
    """
    facts = json.dumps(listing_facts(listing), ensure_ascii=False, default=str)
    system = listing_enrichment_prompt(org_name)
    messages = [Message.user(f"Listing facts:\n{facts}")]

    result = EnrichmentResult(description="")
    for attempt in (1, 2):
        completion = await gateway.complete(
            CompletionRequest(
                messages=messages,
                system=system,
                # Copywriting, so not deterministic — but the facts are fixed
                # by the prompt, not by the sampler.
                temperature=0.7,
                max_tokens=400,
            ),
            context=call_context,
            model=model,
        )
        result.usage = result.usage + completion.usage
        result.latency_ms += completion.latency_ms
        result.model = completion.model
        result.provider = completion.provider
        result.attempts = attempt

        text = completion.content.strip()
        problems = unsupported_claims(text, listing)
        if not problems:
            result.description = text
            result.accepted = True
            result.rejected_claims = []
            return result

        logger.warning(
            "enrichment.unsupported_claims",
            reference=listing.reference_code,
            attempt=attempt,
            problems=problems,
        )
        result.rejected_claims = problems
        if attempt == 2:
            break

        messages = [
            *messages,
            Message.assistant(text),
            Message.user(
                "Your description mentioned "
                + ", ".join(problems)
                + ". The listing facts do not support that. Rewrite it using only "
                "what the JSON states, and leave out anything it does not mention."
            ),
        ]

    logger.error(
        "enrichment.rejected",
        reference=listing.reference_code,
        problems=result.rejected_claims,
    )
    result.description = ""
    result.accepted = False
    return result
