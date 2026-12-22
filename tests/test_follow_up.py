"""The follow-up drafter, with a scripted model.

Unit-level: the agent is driven directly rather than through an endpoint,
because nothing calls it over HTTP — a job will.
"""

from __future__ import annotations

import pytest_asyncio

from app.agents.follow_up import build_follow_up_drafter, draft_follow_up, lead_brief
from app.agents.tools.registry import ToolContext
from app.core import context
from app.llm.gateway import CallContext, LLMGateway
from app.models import Lead
from app.models.enums import LeadStatus, LeadTemperature, LLMPurpose
from tests.conftest import make_property
from tests.test_api_chat import ScriptedProvider, _call, _say


@pytest_asyncio.fixture
async def lead(db, org_a) -> Lead:
    with context.acting_as(org_a.id):
        row = Lead(
            org_id=org_a.id,
            full_name="Asha Rao",
            phone="+919812345678",
            budget_max=10_000_000.0,
            bedrooms_min=2,
            preferred_cities=["Pune"],
            preferred_localities=["Baner"],
            timeline_months=3,
            status=LeadStatus.QUALIFIED,
            temperature=LeadTemperature.WARM,
            consent_to_contact=True,
        )
        db.add(row)
        db.add(make_property(org_a, "PNQ-001", price=9_200_000.0, locality="Baner"))
        await db.commit()
    return row


def _agent(org, completions: list) -> tuple:
    provider = ScriptedProvider(completions)
    return build_follow_up_drafter(LLMGateway(primary=provider), org), provider


async def _run(agent, lead, db, org):
    return await draft_follow_up(
        agent,
        lead,
        tool_context=ToolContext(db=db, org_id=org.id, lead_id=lead.id),
        call_context=CallContext(purpose=LLMPurpose.FOLLOW_UP_DRAFT, lead_id=lead.id),
    )


async def test_a_grounded_draft_cites_a_real_listing(db, org_a, lead):
    agent, provider = _agent(
        org_a,
        [
            _call("search_listings", {"city": "Pune", "bedrooms_min": 2, "budget_max": 10000000}),
            _say(
                "Hi Asha, a 2 BHK in Baner (PNQ-001) has come up at Rs 92 lakh, within "
                "your budget. Shall I arrange a visit this week?"
            ),
        ],
    )

    with context.acting_as(org_a.id):
        draft = await _run(agent, lead, db, org_a)

    assert draft.sendable is True
    assert "PNQ-001" in draft.message
    assert [c.ref for c in draft.citations] == ["PNQ-001"]
    # The lead's own facts reached the model as context, not as a tool call.
    assert "Asha Rao" in provider.requests[0].system
    assert "Baner" in provider.requests[0].system


async def test_no_draft_is_written_without_consent(db, org_a, lead):
    with context.acting_as(org_a.id):
        lead.consent_to_contact = False
        await db.commit()

    agent, provider = _agent(org_a, [_say("Hi Asha, just checking in!")])
    with context.acting_as(org_a.id):
        draft = await _run(agent, lead, db, org_a)

    assert draft.sendable is False
    assert draft.blocked_reason == "no consent on record"
    assert draft.message == ""
    # The guard runs before the model, so this cost nothing.
    assert provider.requests == []


async def test_do_not_disturb_blocks_the_draft(db, org_a, lead):
    with context.acting_as(org_a.id):
        lead.do_not_disturb = True
        await db.commit()

    agent, provider = _agent(org_a, [_say("Hi Asha!")])
    with context.acting_as(org_a.id):
        draft = await _run(agent, lead, db, org_a)

    assert draft.blocked_reason == "do_not_disturb"
    assert provider.requests == []


async def test_an_invented_listing_leaves_no_draft_at_all(db, org_a, lead):
    """A human writing it themselves beats sending a fabricated reference."""
    fabrication = _say("Hi Asha, PNQ-777 in Baner at Rs 88 lakh looks perfect for you.")
    agent, provider = _agent(org_a, [fabrication, fabrication])

    with context.acting_as(org_a.id):
        draft = await _run(agent, lead, db, org_a)

    assert draft.sendable is False
    assert draft.grounded is False
    assert draft.message == ""
    # It was given a second chance before being dropped.
    assert len(provider.requests) == 2


async def test_the_brief_stays_quiet_about_what_we_do_not_know(db, org_a):
    bare = Lead(org_id=org_a.id, consent_to_contact=True)
    brief = lead_brief(bare)
    assert "very little" in brief
    assert "budget" not in brief
