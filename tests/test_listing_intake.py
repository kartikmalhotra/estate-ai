"""Owner intake, with a scripted model.

The model is stubbed so these assert the orchestration and the two guarantees
the agent is built around: nothing it records reaches a buyer, and nothing it
says about price comes from the model itself.
"""

from __future__ import annotations

import json

import pytest
from sqlalchemy import select

from app.core import context
from app.models import Property
from app.models.enums import PropertyStatus
from tests.conftest import make_property
from tests.test_api_chat import ScriptedProvider, _call, _say

OWNER_FLAT = {
    "city": "Pune",
    "listing_type": "sale",
    "property_type": "apartment",
    "price": "1.1 Cr",
    "area_sqft": 1250,
    "locality": "Baner",
    "bedrooms": 3,
    "bathrooms": 2,
}


@pytest.fixture
def script(app):
    """Install a scripted provider for this test's app instance."""
    from app.api.deps import get_gateway
    from app.llm.gateway import LLMGateway

    def _install(completions: list) -> ScriptedProvider:
        provider = ScriptedProvider(completions)
        app.dependency_overrides[get_gateway] = lambda: LLMGateway(primary=provider)
        return provider

    yield _install
    app.dependency_overrides.clear()


async def test_intake_records_an_unpublished_draft(client, db, org_a, api_key_for, script):
    script(
        [
            _call("draft_listing", OWNER_FLAT),
            _say("Thanks — I've recorded it as PUN-D001. What's the best number to reach you on?"),
        ]
    )
    key = await api_key_for(org_a)

    response = await client.post(
        "/v1/chat/intake",
        headers={"X-API-Key": key},
        json={"message": "I want to sell my 3 BHK in Baner, asking 1.1 crore"},
    )
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["tools_used"] == ["draft_listing"]
    assert body["grounded"] is True
    assert body["draft"]["reference_code"] == "PUN-D001"
    assert body["draft"]["status"] == "draft"
    # The budget shorthand the owner used was normalised to rupees.
    assert body["draft"]["price"] == 11_000_000
    # The agent is told what a colleague still needs, and so is the caller.
    assert "owner_phone" in body["missing_information"]

    with context.acting_as(org_a.id):
        listing = await db.scalar(select(Property).where(Property.reference_code == "PUN-D001"))
    assert listing is not None
    assert listing.status is PropertyStatus.DRAFT
    assert listing.city == "Pune"
    assert listing.title == "3 BHK apartment in Baner"


async def test_a_recorded_draft_is_never_shown_to_a_buyer(client, org_a, api_key_for, script):
    """The whole point of DRAFT: unverified stock stays off the market."""
    script([_call("draft_listing", OWNER_FLAT), _say("Recorded as PUN-D001.")])
    key = await api_key_for(org_a)
    await client.post(
        "/v1/chat/intake",
        headers={"X-API-Key": key},
        json={"message": "listing my flat in Baner"},
    )

    script(
        [
            _call("search_listings", {"city": "Pune", "bedrooms_min": 3}),
            _say("I don't have any 3 BHKs in Pune on our books right now."),
        ]
    )
    response = await client.post(
        "/v1/chat",
        headers={"X-API-Key": key},
        json={"message": "any 3 BHK in Pune?"},
    )
    body = response.json()
    assert body["properties"] == []
    assert "PUN-D001" not in body["message"]


async def test_a_live_listing_cannot_be_edited_by_the_agent(client, db, org_a, api_key_for, script):
    with context.acting_as(org_a.id):
        db.add(make_property(org_a, "PNQ-001", price=9_200_000.0))
        await db.commit()

    provider = script(
        [
            _call("update_draft_listing", {"reference_code": "PNQ-001", "price": 4_000_000}),
            _say("I can't change a listing that's already live — a colleague will help."),
        ]
    )
    key = await api_key_for(org_a)

    response = await client.post(
        "/v1/chat/intake",
        headers={"X-API-Key": key},
        json={"message": "drop the price on PNQ-001 to 40 lakh"},
    )
    assert response.status_code == 200, response.text

    result = provider.requests[1].messages[-1].tool_results[0]
    assert result.is_error is True
    assert "already a live listing" in result.content

    with context.acting_as(org_a.id):
        listing = await db.scalar(select(Property).where(Property.reference_code == "PNQ-001"))
    assert listing.price == 9_200_000.0


async def test_the_same_property_is_not_drafted_twice(client, db, org_a, api_key_for, script):
    provider = script(
        [
            _call("draft_listing", OWNER_FLAT),
            _call("draft_listing", OWNER_FLAT),
            _say("It's recorded as PUN-D001."),
        ]
    )
    key = await api_key_for(org_a)

    await client.post(
        "/v1/chat/intake",
        headers={"X-API-Key": key},
        json={"message": "selling my 3 BHK in Baner"},
    )

    second = json.loads(provider.requests[2].messages[-1].tool_results[0].content)
    assert second["created"] is False
    assert second["reference"] == "PUN-D001"

    with context.acting_as(org_a.id):
        drafts = list(
            await db.scalars(select(Property).where(Property.status == PropertyStatus.DRAFT))
        )
    assert len(drafts) == 1


async def test_price_guidance_admits_when_the_comparison_is_too_thin(
    client, db, org_a, api_key_for, script
):
    with context.acting_as(org_a.id):
        db.add_all(
            [
                make_property(org_a, "PNQ-001", bedrooms=3, price=10_000_000.0),
                make_property(org_a, "PNQ-002", bedrooms=3, price=12_000_000.0),
            ]
        )
        await db.commit()

    provider = script(
        [
            _call(
                "price_guidance",
                {"city": "Pune", "listing_type": "sale", "bedrooms": 3, "locality": "Baner"},
            ),
            _say("We only have two comparable 3 BHKs on our books — too few to quote a range."),
        ]
    )
    key = await api_key_for(org_a)

    response = await client.post(
        "/v1/chat/intake",
        headers={"X-API-Key": key},
        json={"message": "what is my 3 BHK in Baner worth?"},
    )
    assert response.status_code == 200, response.text

    payload = json.loads(provider.requests[1].messages[-1].tool_results[0].content)
    assert payload["enough_data"] is False
    assert payload["comparables"] == 2
    assert response.json()["grounded"] is True


async def test_an_invented_valuation_is_refused(client, org_a, api_key_for, script):
    """A figure the agent made up is the one thing an owner must never be given."""
    valuation = _say("Your flat should fetch about Rs 1.4 crore in Baner today.")
    script([valuation, valuation])
    key = await api_key_for(org_a)

    response = await client.post(
        "/v1/chat/intake",
        headers={"X-API-Key": key},
        json={"message": "what is my flat worth?"},
    )
    body = response.json()
    assert body["grounded"] is False
    assert "1.4 crore" not in body["message"]
    assert "colleague" in body["message"]


async def test_draft_references_are_numbered_per_organisation(
    client, db, org_a, org_b, api_key_for, script
):
    """Two agencies in the same city each get their own sequence."""
    key_a = await api_key_for(org_a)
    key_b = await api_key_for(org_b)

    for key in (key_a, key_b):
        script([_call("draft_listing", OWNER_FLAT), _say("Recorded.")])
        response = await client.post(
            "/v1/chat/intake",
            headers={"X-API-Key": key},
            json={"message": "selling my 3 BHK in Baner"},
        )
        assert response.json()["draft"]["reference_code"] == "PUN-D001"

    for org in (org_a, org_b):
        with context.acting_as(org.id):
            drafts = list(
                await db.scalars(select(Property).where(Property.status == PropertyStatus.DRAFT))
            )
        assert [d.reference_code for d in drafts] == ["PUN-D001"]
