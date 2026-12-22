"""Listing enrichment: copy written from one row's facts, and the checks on it.

The model is scripted, so these assert what happens to its output — which
drafts are kept, which are thrown away, and what reaches the database.
"""

from __future__ import annotations

import pytest

from app.agents.listing_enrichment import listing_facts, unsupported_claims
from app.core import context
from tests.conftest import make_property
from tests.test_api_chat import ScriptedProvider, _say

GOOD_COPY = (
    "A 2 BHK apartment in Baner, Pune, spread over 1100 sq ft with two bathrooms. "
    "The home is unfurnished and priced at Rs 92 lakh. Well suited to a small "
    "family looking to settle in the western suburbs of the city."
)


@pytest.fixture
def script(app):
    from app.api.deps import get_gateway
    from app.llm.gateway import LLMGateway

    def _install(completions: list) -> ScriptedProvider:
        provider = ScriptedProvider(completions)
        app.dependency_overrides[get_gateway] = lambda: LLMGateway(primary=provider)
        return provider

    yield _install
    app.dependency_overrides.clear()


@pytest.fixture
async def listing(db, org_a):
    with context.acting_as(org_a.id):
        row = make_property(
            org_a,
            "PNQ-001",
            description="2bhk baner",
            amenities=["lift", "parking"],
        )
        db.add(row)
        await db.commit()
    return row


async def test_accepted_copy_is_saved_and_the_embedding_marked_stale(
    client, db, org_a, user_a, login, listing, script
):
    script([_say(GOOD_COPY)])
    headers = await login("acme-realty", "agent@acmerealty.in")

    response = await client.post(f"/v1/properties/{listing.id}/enrich", headers=headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["accepted"] is True
    assert body["applied"] is True
    assert body["attempts"] == 1

    with context.acting_as(org_a.id):
        await db.refresh(listing)
    assert listing.description == GOOD_COPY
    assert "1100 sqft" in listing.search_document
    # The text the vector was built from changed, so the vector is stale.
    assert listing.embedding_updated_at is None


async def test_an_invented_amenity_is_retried_then_thrown_away(
    client, db, org_a, user_a, login, listing, script
):
    invented = _say(
        "A 2 BHK in Baner with access to a clubhouse and swimming pool, "
        "1100 sq ft, priced at Rs 92 lakh."
    )
    provider = script([invented, invented])
    headers = await login("acme-realty", "agent@acmerealty.in")

    response = await client.post(f"/v1/properties/{listing.id}/enrich", headers=headers)
    body = response.json()

    assert body["accepted"] is False
    assert body["applied"] is False
    assert body["description"] == ""
    assert "clubhouse" in body["rejected_claims"]
    assert body["attempts"] == 2
    # The retry named the problem rather than just asking again.
    assert "clubhouse" in provider.requests[1].messages[-1].content

    with context.acting_as(org_a.id):
        await db.refresh(listing)
    assert listing.description == "2bhk baner"


async def test_legal_claims_are_never_accepted(client, org_a, user_a, login, listing, script):
    """Even a true RERA number does not make a description the place to say so."""
    claim = _say("A RERA approved 2 BHK in Baner with clear title, 1100 sq ft at Rs 92 lakh.")
    script([claim, claim])
    headers = await login("acme-realty", "agent@acmerealty.in")

    response = await client.post(f"/v1/properties/{listing.id}/enrich", headers=headers)
    body = response.json()
    assert body["accepted"] is False
    assert {"rera", "approved", "clear title"} <= set(body["rejected_claims"])


async def test_apply_false_returns_the_copy_without_saving_it(
    client, db, org_a, user_a, login, listing, script
):
    script([_say(GOOD_COPY)])
    headers = await login("acme-realty", "agent@acmerealty.in")

    response = await client.post(
        f"/v1/properties/{listing.id}/enrich", headers=headers, params={"apply": "false"}
    )
    body = response.json()
    assert body["accepted"] is True
    assert body["applied"] is False
    assert body["description"] == GOOD_COPY

    with context.acting_as(org_a.id):
        await db.refresh(listing)
    assert listing.description == "2bhk baner"


async def test_listed_amenities_may_be_mentioned(org_a):
    row = make_property(org_a, "PNQ-002", amenities=["lift", "covered parking"])
    text = "A bright flat with a lift and covered parking, close to everything."
    assert unsupported_claims(text, row) == []


async def test_the_facts_handed_to_the_model_exclude_owner_contact(org_a):
    row = make_property(org_a, "PNQ-003", owner_name="Asha Rao", owner_phone="+919812345678")
    facts = listing_facts(row)
    assert "Asha Rao" not in str(facts)
    assert "owner_phone" not in facts
