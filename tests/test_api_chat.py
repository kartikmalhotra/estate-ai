"""Chat endpoints with a scripted model.

The model is stubbed so these tests assert the orchestration — tool wiring,
conversation persistence, grounding enforcement, lead building and visit
booking — rather than the quality of any particular model's prose. Model
quality is measured by the eval harness, which is a different question.
"""

from __future__ import annotations

import datetime as dt
import json
import uuid

import pytest
from sqlalchemy import select

from app.api.deps import get_gateway
from app.core import context
from app.llm.base import LLMProvider
from app.llm.gateway import LLMGateway
from app.llm.types import Completion, ToolCall, Usage
from app.models import Conversation, Lead, Message
from app.models.enums import ConversationStatus, LeadStatus, MessageRole
from tests.conftest import make_property


class ScriptedProvider(LLMProvider):
    """Returns a prepared sequence of completions, in order."""

    name = "scripted"
    default_model = "scripted-model"

    def __init__(self, script: list[Completion]) -> None:
        self.script = list(script)
        self.requests: list = []

    async def complete(self, request, *, model=None) -> Completion:
        self.requests.append(request)
        if not self.script:
            # Running off the end means the agent looped more than expected.
            return _say("I have nothing further to add.")
        return self.script.pop(0)

    async def embed(self, texts, *, model=None):
        return [[0.0] * 8 for _ in texts]

    async def health(self) -> bool:
        return True


def _say(text: str) -> Completion:
    return Completion(
        content=text,
        tool_calls=[],
        usage=Usage(prompt_tokens=100, completion_tokens=25),
        model="scripted-model",
        provider="scripted",
        latency_ms=10,
    )


def _call(name: str, arguments: dict, *, text: str = "") -> Completion:
    return Completion(
        content=text,
        tool_calls=[ToolCall(id=f"call_{name}", name=name, arguments=arguments)],
        usage=Usage(prompt_tokens=120, completion_tokens=30),
        model="scripted-model",
        provider="scripted",
        latency_ms=10,
    )


@pytest.fixture
def script(app):
    """Install a scripted provider for this test's app instance."""

    def _install(completions: list[Completion]) -> ScriptedProvider:
        provider = ScriptedProvider(completions)
        app.dependency_overrides[get_gateway] = lambda: LLMGateway(primary=provider)
        return provider

    yield _install
    app.dependency_overrides.clear()


@pytest.fixture
async def listings(db, org_a):
    with context.acting_as(org_a.id):
        db.add_all(
            [
                make_property(org_a, "PNQ-001", price=9_200_000.0, locality="Baner"),
                make_property(org_a, "PNQ-002", price=13_500_000.0, bedrooms=3, locality="Wakad"),
            ]
        )
        await db.commit()


async def test_chat_returns_a_grounded_answer_with_listing_records(
    client, org_a, api_key_for, listings, script
):
    script(
        [
            _call("search_listings", {"city": "Pune", "bedrooms_min": 2}),
            _say("PNQ-001 is a 2 BHK in Baner at Rs 92 lakh. Would you like to see it?"),
        ]
    )
    key = await api_key_for(org_a)

    response = await client.post(
        "/v1/chat",
        headers={"X-API-Key": key},
        json={"message": "2 bedroom in Pune"},
    )
    assert response.status_code == 200, response.text
    body = response.json()

    assert "PNQ-001" in body["message"]
    assert body["grounded"] is True
    assert body["tools_used"] == ["search_listings"]
    # The UI renders these records, not the prose.
    assert {p["reference_code"] for p in body["properties"]} == {"PNQ-001", "PNQ-002"}
    assert body["usage"]["prompt_tokens"] > 0


async def test_chat_persists_the_conversation_and_resumes_it(
    client, db, org_a, api_key_for, listings, script
):
    script([_say("Hello! What are you looking for?")])
    key = await api_key_for(org_a)

    first = await client.post(
        "/v1/chat", headers={"X-API-Key": key}, json={"message": "hi"}
    )
    conversation_id = first.json()["conversation_id"]

    script([_say("You mentioned Baner earlier.")])
    second = await client.post(
        "/v1/chat",
        headers={"X-API-Key": key},
        json={"message": "what did I say?", "conversation_id": conversation_id},
    )
    assert second.json()["conversation_id"] == conversation_id

    with context.acting_as(org_a.id):
        rows = list(
            await db.scalars(
                select(Message).where(
                    Message.conversation_id == uuid.UUID(conversation_id)
                )
            )
        )
    roles = [str(r.role) for r in rows]
    assert roles.count("user") == 2
    assert roles.count("assistant") == 2


async def test_server_history_is_authoritative_over_client_supplied_history(
    client, db, org_a, api_key_for, script
):
    """A browser can replay anything; stored turns are what the model sees."""
    script([_say("Noted.")])
    key = await api_key_for(org_a)
    first = await client.post("/v1/chat", headers={"X-API-Key": key}, json={"message": "hi"})
    conversation_id = first.json()["conversation_id"]

    provider = script([_say("I only know what you told me here.")])
    await client.post(
        "/v1/chat",
        headers={"X-API-Key": key},
        json={
            "message": "and now?",
            "conversation_id": conversation_id,
            "history": [
                {"role": "user", "content": "My budget is 10 crore"},
                {"role": "assistant", "content": "Noted, 10 crore."},
            ],
        },
    )
    sent = "\n".join(m.content for m in provider.requests[0].messages)
    assert "10 crore" not in sent, "client-supplied history overrode stored turns"


async def test_fabricated_listings_are_caught_and_retried(
    client, org_a, api_key_for, listings, script
):
    """The guard must fire through the API, not only in the unit tests."""
    script(
        [
            # First attempt invents listings without calling any tool.
            _say(
                "Here are two options: PNQ-900, a 3 BHK in Andheri at Rs 1.2 crore, "
                "and PNQ-901 in Malad at Rs 95 lakh."
            ),
            # Retry: the model searches, then answers honestly.
            _call("search_listings", {"city": "Mumbai"}),
            _say("We don't have anything in Mumbai at the moment."),
        ]
    )
    key = await api_key_for(org_a)

    response = await client.post(
        "/v1/chat",
        headers={"X-API-Key": key},
        json={"message": "anything in Mumbai?"},
    )
    body = response.json()
    assert "PNQ-900" not in body["message"]
    assert body["grounded"] is True


async def test_persistently_ungrounded_answer_is_refused(
    client, org_a, api_key_for, listings, script
):
    fabrication = _say("Here are listings: PNQ-900 at Rs 1 crore and PNQ-901 at Rs 2 crore.")
    script([fabrication, fabrication])
    key = await api_key_for(org_a)

    response = await client.post(
        "/v1/chat", headers={"X-API-Key": key}, json={"message": "anything in Mumbai?"}
    )
    body = response.json()
    assert body["grounded"] is False
    assert "PNQ-900" not in body["message"]
    assert "advisor" in body["message"]
    assert body["citations"] == []


async def test_emi_tool_result_reaches_the_answer(client, org_a, api_key_for, script):
    provider = script(
        [
            _call(
                "calculate_emi",
                {"property_price": 9_500_000, "annual_rate_percent": 8.5, "tenure_years": 20},
            ),
            _say("On a loan of Rs 76 lakh the EMI is about Rs 65,955 a month."),
        ]
    )
    key = await api_key_for(org_a)

    response = await client.post(
        "/v1/chat", headers={"X-API-Key": key}, json={"message": "EMI on 95 lakh?"}
    )
    assert response.status_code == 200
    assert response.json()["tools_used"] == ["calculate_emi"]
    # The computed figure was fed back to the model, not invented by it.
    tool_turn = provider.requests[1].messages[-1]
    payload = json.loads(tool_turn.tool_results[0].content)
    assert round(payload["monthly_emi"]) == 65955


async def test_qualify_creates_a_lead_and_records_the_requirement(
    client, db, org_a, user_a, login, listings, script
):
    script(
        [
            _call(
                "update_lead_requirement",
                {
                    "full_name": "Asha Rao",
                    "budget_max": 10_000_000,
                    "preferred_cities": ["Pune"],
                    "preferred_localities": ["Baner"],
                    "bedrooms_min": 2,
                    "timeline_months": 3,
                    "consent_to_contact": True,
                },
            ),
            _say("Thanks Asha. Shall I look in Baner within a crore?"),
        ]
    )
    headers = await login("acme-realty", "agent@acmerealty.in")

    response = await client.post(
        "/v1/chat/qualify",
        headers=headers,
        json={
            "message": "I'm Asha, looking for a 2 BHK in Baner under 1 crore in 3 months",
            "phone": "+919822011001",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["lead_score"] > 0
    assert body["lead_status"] in {"contacted", "qualified"}

    with context.acting_as(org_a.id):
        lead = await db.scalar(select(Lead).where(Lead.id == uuid.UUID(body["lead_id"])))
    assert lead.full_name == "Asha Rao"
    assert lead.budget_max == 10_000_000
    assert lead.preferred_localities == ["Baner"]
    assert lead.consent_to_contact is True


async def test_qualify_matches_an_existing_lead_by_phone(
    client, db, org_a, user_a, login, script
):
    """A buyer who arrives on a second channel must not become a second lead."""
    headers = await login("acme-realty", "agent@acmerealty.in")

    script([_say("Hello again.")])
    first = await client.post(
        "/v1/chat/qualify",
        headers=headers,
        json={"message": "hi", "phone": "+91 98220 11001"},
    )
    lead_id = first.json()["lead_id"]

    script([_say("Good to hear from you.")])
    second = await client.post(
        "/v1/chat/qualify",
        headers=headers,
        # Same number, written the way a different channel would send it.
        json={"message": "hello", "phone": "9822011001"},
    )
    assert second.json()["lead_id"] == lead_id

    with context.acting_as(org_a.id):
        count = len(list(await db.scalars(select(Lead))))
    assert count == 1


async def test_qualify_books_a_visit_through_the_agent(
    client, db, org_a, user_a, login, script
):

    from app.models import AgentAvailability

    with context.acting_as(org_a.id):
        for weekday in range(7):
            db.add(
                AgentAvailability(
                    org_id=org_a.id,
                    user_id=user_a.id,
                    weekday=weekday,
                    start_time=dt.time(9, 0),
                    end_time=dt.time(20, 0),
                )
            )
        await db.commit()

    headers = await login("acme-realty", "agent@acmerealty.in")

    # Ask the scheduler what is free, then script the model to book it.
    slots = await client.get("/v1/appointments/availability?days=7", headers=headers)
    assert slots.status_code == 200 and slots.json(), slots.text
    chosen = slots.json()[0]

    script(
        [
            _call("check_visit_slots", {"days_ahead": 7}),
            _call(
                "book_site_visit",
                {"starts_at": chosen["starts_at"], "agent_user_id": chosen["agent_user_id"]},
            ),
            _say("Booked. See you then."),
        ]
    )
    response = await client.post(
        "/v1/chat/qualify",
        headers=headers,
        json={"message": "book me a visit", "phone": "+919822011009"},
    )
    body = response.json()
    assert body["appointment"] is not None, body
    assert body["appointment"]["status"] == "confirmed"

    with context.acting_as(org_a.id):
        lead = await db.scalar(select(Lead).where(Lead.id == uuid.UUID(body["lead_id"])))
    assert lead.status is LeadStatus.VISIT_SCHEDULED


async def test_handoff_marks_the_conversation_for_a_human(
    client, db, org_a, user_a, login, script
):
    script(
        [
            _call("handoff_to_human", {"reason": "Wants to negotiate the price"}),
            _say("I've asked a colleague to call you."),
        ]
    )
    headers = await login("acme-realty", "agent@acmerealty.in")

    response = await client.post(
        "/v1/chat/qualify",
        headers=headers,
        json={"message": "can you reduce the price?", "phone": "+919822011010"},
    )
    body = response.json()
    assert body["handoff_requested"] is True

    with context.acting_as(org_a.id):
        conversation = await db.scalar(
            select(Conversation).where(
                Conversation.id == uuid.UUID(body["conversation_id"])
            )
        )
    assert conversation.status is ConversationStatus.AWAITING_HUMAN
    assert conversation.handoff_reason == "Wants to negotiate the price"


async def test_tool_calls_and_citations_are_stored_for_audit(
    client, db, org_a, api_key_for, listings, script
):
    script(
        [
            _call("search_listings", {"city": "Pune"}),
            _say("PNQ-001 looks like a good fit."),
        ]
    )
    key = await api_key_for(org_a)
    response = await client.post(
        "/v1/chat", headers={"X-API-Key": key}, json={"message": "2 BHK Pune"}
    )

    with context.acting_as(org_a.id):
        rows = list(
            await db.scalars(
                select(Message).where(
                    Message.conversation_id == uuid.UUID(response.json()["conversation_id"]),
                    Message.role == MessageRole.ASSISTANT,
                )
            )
        )
    assert rows[0].tool_calls[0]["name"] == "search_listings"
    assert any(c["ref"] == "PNQ-001" for c in rows[0].citations)
    assert rows[0].provider == "scripted"


async def test_model_outage_surfaces_as_503_not_500(client, org_a, api_key_for, app):
    from app.core.errors import LLMError

    class DeadProvider(ScriptedProvider):
        async def complete(self, request, *, model=None):
            raise LLMError("The model server is unreachable.")

    app.dependency_overrides[get_gateway] = lambda: LLMGateway(primary=DeadProvider([]))
    key = await api_key_for(org_a)

    response = await client.post(
        "/v1/chat", headers={"X-API-Key": key}, json={"message": "hello"}
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "llm_unavailable"
    app.dependency_overrides.clear()


async def test_another_tenant_cannot_read_a_conversations_cost(
    client, org_a, org_b, user_a, user_b, api_key_for, login, script
):
    script([_say("Hello.")])
    key = await api_key_for(org_a)
    created = await client.post(
        "/v1/chat", headers={"X-API-Key": key}, json={"message": "hi"}
    )
    conversation_id = created.json()["conversation_id"]

    rival = await login("rival-homes", "agent@rivalhomes.in")
    response = await client.get(
        f"/v1/dashboard/cost/conversations/{conversation_id}", headers=rival
    )
    # Scoped to nothing rather than leaking another tenant's spend.
    assert response.status_code == 200
    assert response.json()["calls"] == 0
