"""Grounding checks.

The fabricated answers here are taken verbatim from a real run of a 7B model
against the seeded catalogue — it invented two Mumbai listings, with reference
codes, having called no tool at all.
"""

from __future__ import annotations

import pytest

from app.agents.grounding import REFUSAL, check_grounding, supported_references
from app.agents.runtime import AgentTurn, ToolInvocation
from app.agents.tools.registry import Citation


def turn(content: str, *, refs: list[str] | None = None, tools: list[str] | None = None):
    return AgentTurn(
        content=content,
        citations=[Citation(kind="listing", ref=r, label=r) for r in (refs or [])],
        invocations=[ToolInvocation(t, {}, True, "ok") for t in (tools or [])],
    )


# Observed verbatim from a qwen2.5:7b run.
FABRICATED = """I searched for properties in Mumbai under Rs 50 lakh and found a few options.
1. **PNQ-003:** Modern 2 BHK in Andheri, Price: Rs 48 lakh, Area: 950 sqft
2. **PNQ-004:** Comfortable 2 BHK in Malad, Price: Rs 49 lakh, Area: 1000 sqft"""


def test_fabricated_listings_are_rejected():
    verdict = check_grounding(turn(FABRICATED))
    assert verdict.grounded is False
    assert verdict.unsupported_refs == ["PNQ-003", "PNQ-004"]
    assert "no tool returned" in (verdict.reason or "")


def test_retrieved_listings_are_accepted():
    verdict = check_grounding(
        turn(
            "PNQ-001 is a 2 BHK in Baner at Rs 92 lakh with covered parking.",
            refs=["PNQ-001"],
            tools=["search_listings"],
        )
    )
    assert verdict.grounded is True


def test_honest_no_results_is_accepted():
    """Saying we have nothing must never be treated as a hallucination."""
    verdict = check_grounding(
        turn(
            "We don't have anything in Mumbai right now. Shall I look in Pune?",
            tools=["search_listings"],
        )
    )
    assert verdict.grounded is True


def test_follow_up_about_an_earlier_listing_is_accepted():
    """A second question about a listing already retrieved is still grounded."""
    verdict = check_grounding(
        turn("PNQ-001 has covered parking and a gym."),
        known_references={"PNQ-001"},
    )
    assert verdict.grounded is True


def test_describing_stock_with_no_retrieval_is_rejected():
    """Invented listings without reference codes are caught by claim shape."""
    verdict = check_grounding(
        turn("Here are two options: a 3 BHK in Andheri at Rs 1.2 crore and a 2 BHK nearby.")
    )
    assert verdict.grounded is False
    assert "without retrieval" in (verdict.reason or "")


def test_price_quote_without_retrieval_is_rejected():
    verdict = check_grounding(turn("A 2 BHK in Baner would cost around Rs 95 lakh."))
    assert verdict.grounded is False


def test_general_advice_without_retrieval_is_allowed():
    """Not every reply is about stock; advice must not be blocked."""
    verdict = check_grounding(
        turn(
            "Stamp duty in Maharashtra is paid at registration, and is separate "
            "from the agreement value. What area are you considering?"
        )
    )
    assert verdict.grounded is True


def test_greeting_is_allowed():
    verdict = check_grounding(turn("Hello! What kind of home are you looking for?"))
    assert verdict.grounded is True


def test_empty_answer_is_not_flagged():
    assert check_grounding(turn("")).grounded is True


def test_emi_answer_is_grounded_by_the_calculation_tool():
    """A loan figure comes from arithmetic, not from listing retrieval.

    Quoting "Rs 76 lakh" after calling calculate_emi must not be mistaken for
    an invented listing price, or every affordability question would be
    refused.
    """
    verdict = check_grounding(
        turn(
            "On a loan of Rs 76 lakh at 8.5% over 20 years the EMI is about "
            "Rs 65,955 a month.",
            tools=["calculate_emi"],
        )
    )
    assert verdict.grounded is True, verdict.reason


def test_price_quoted_with_no_tool_at_all_is_still_rejected():
    verdict = check_grounding(turn("A 2 BHK in Baner would cost around Rs 95 lakh."))
    assert verdict.grounded is False


def test_supported_references_only_counts_listings():
    t = AgentTurn(
        content="",
        citations=[
            Citation(kind="listing", ref="PNQ-001", label="x"),
            Citation(kind="calculation", ref="emi", label="y"),
        ],
    )
    assert supported_references(t) == {"PNQ-001"}


@pytest.mark.parametrize(
    "correction_case",
    [
        (["PNQ-999"], "PNQ-999"),
        ([], "without retrieving"),
    ],
)
def test_correction_message_names_the_problem(correction_case):
    refs, expected = correction_case
    verdict = check_grounding(
        turn(
            "Here are listings: PNQ-999 at Rs 1 crore."
            if refs
            else "Here are two properties: a 3 BHK at Rs 1.2 crore."
        )
    )
    assert verdict.grounded is False
    assert expected in verdict.correction


def test_refusal_text_offers_a_way_forward():
    """A refusal should not be a dead end for the buyer."""
    assert "advisor" in REFUSAL
    assert "search again" in REFUSAL
