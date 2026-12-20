"""Authentication and tenant isolation over HTTP.

The isolation tests here deliberately go through the real API rather than the
ORM: a correct data layer behind a handler that forgot to scope is still a
leak, and this is the layer a customer can reach.
"""

from __future__ import annotations

import pytest

from app.core import context
from tests.conftest import make_property


@pytest.fixture
async def acme_listing(db, org_a):
    with context.acting_as(org_a.id):
        listing = make_property(org_a, "ACME-1", price=9_200_000.0)
        db.add(listing)
        await db.commit()
    return listing


@pytest.fixture
async def rival_listing(db, org_b):
    with context.acting_as(org_b.id):
        listing = make_property(org_b, "RIVAL-1", price=6_000_000.0)
        db.add(listing)
        await db.commit()
    return listing


async def test_login_returns_a_token_pair(client, org_a, user_a):
    response = await client.post(
        "/v1/auth/login",
        json={
            "org_slug": "acme-realty",
            "email": "agent@acmerealty.in",
            "password": "Sup3r-Secret-Pass!",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["access_token"] and body["refresh_token"]
    assert body["expires_in"] > 0


async def test_wrong_password_is_rejected(client, org_a, user_a):
    response = await client.post(
        "/v1/auth/login",
        json={
            "org_slug": "acme-realty",
            "email": "agent@acmerealty.in",
            "password": "not-the-password",
        },
    )
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthenticated"


async def test_unknown_account_gives_the_same_error_as_a_wrong_password(client, org_a, user_a):
    """Distinguishing the two tells an attacker which accounts exist."""
    wrong_password = await client.post(
        "/v1/auth/login",
        json={
            "org_slug": "acme-realty",
            "email": "agent@acmerealty.in",
            "password": "not-the-password",
        },
    )
    no_such_user = await client.post(
        "/v1/auth/login",
        json={
            "org_slug": "acme-realty",
            "email": "nobody@acmerealty.in",
            "password": "not-the-password",
        },
    )
    assert wrong_password.status_code == no_such_user.status_code == 401
    assert wrong_password.json() == no_such_user.json()


async def test_login_is_scoped_to_the_organisation(client, org_a, org_b, user_a):
    """The same email under another tenant's slug must not authenticate."""
    response = await client.post(
        "/v1/auth/login",
        json={
            "org_slug": "rival-homes",
            "email": "agent@acmerealty.in",
            "password": "Sup3r-Secret-Pass!",
        },
    )
    assert response.status_code == 401


async def test_requests_without_credentials_are_rejected(client):
    response = await client.get("/v1/properties")
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "credentials_missing"


async def test_garbage_token_is_rejected(client):
    response = await client.get(
        "/v1/properties", headers={"Authorization": "Bearer not-a-real-token"}
    )
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "token_invalid"


async def test_whoami_reports_the_callers_tenant(client, org_a, user_a, login):
    headers = await login("acme-realty", "agent@acmerealty.in")
    response = await client.get("/v1/auth/me", headers=headers)
    assert response.status_code == 200
    body = response.json()
    assert body["organization"]["slug"] == "acme-realty"
    assert body["user"]["email"] == "agent@acmerealty.in"


async def test_listings_are_scoped_to_the_callers_tenant(
    client, org_a, org_b, user_a, user_b, login, acme_listing, rival_listing
):
    acme = await login("acme-realty", "agent@acmerealty.in")
    rival = await login("rival-homes", "agent@rivalhomes.in")

    acme_refs = {
        item["reference_code"]
        for item in (await client.get("/v1/properties", headers=acme)).json()["items"]
    }
    rival_refs = {
        item["reference_code"]
        for item in (await client.get("/v1/properties", headers=rival)).json()["items"]
    }

    assert acme_refs == {"ACME-1"}
    assert rival_refs == {"RIVAL-1"}


async def test_fetching_another_tenants_listing_by_id_is_a_404(
    client, org_a, org_b, user_a, login, acme_listing, rival_listing
):
    """Knowing the UUID must not be enough."""
    headers = await login("acme-realty", "agent@acmerealty.in")
    response = await client.get(f"/v1/properties/{rival_listing.id}", headers=headers)
    assert response.status_code == 404


async def test_another_tenants_lead_is_not_visible(client, org_a, org_b, user_a, user_b, login):
    rival = await login("rival-homes", "agent@rivalhomes.in")
    created = await client.post(
        "/v1/leads",
        headers=rival,
        json={"full_name": "Rival Buyer", "phone": "+919800000111", "source": "web_chat"},
    )
    assert created.status_code == 201
    rival_lead_id = created.json()["id"]

    acme = await login("acme-realty", "agent@acmerealty.in")
    assert (await client.get(f"/v1/leads/{rival_lead_id}", headers=acme)).status_code == 404
    assert (await client.get("/v1/leads", headers=acme)).json()["total"] == 0


async def test_api_key_authenticates_and_scopes_to_its_tenant(
    client, org_a, api_key_for, acme_listing, rival_listing
):
    key = await api_key_for(org_a)
    response = await client.get("/v1/properties", headers={"X-API-Key": key})
    assert response.status_code == 200
    refs = {item["reference_code"] for item in response.json()["items"]}
    assert refs == {"ACME-1"}


async def test_api_key_cannot_reach_staff_endpoints(client, org_a, api_key_for):
    """A widget key identifies an organisation, not a person."""
    key = await api_key_for(org_a)
    response = await client.get("/v1/auth/users", headers={"X-API-Key": key})
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "user_required"


async def test_revoked_api_key_stops_working(client, db, org_a, api_key_for):
    import datetime as dt

    from sqlalchemy import select

    from app.models import ApiKey

    key = await api_key_for(org_a)
    assert (await client.get("/v1/properties", headers={"X-API-Key": key})).status_code == 200

    with context.acting_as(org_a.id):
        row = await db.scalar(select(ApiKey).where(ApiKey.name == "test-key"))
        row.revoked_at = dt.datetime.now(dt.UTC)
        await db.commit()

    response = await client.get("/v1/properties", headers={"X-API-Key": key})
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "api_key_inactive"


async def test_invalid_api_key_is_rejected(client, org_a):
    response = await client.get("/v1/properties", headers={"X-API-Key": "eak_totally-made-up"})
    assert response.status_code == 401


async def test_agent_cannot_create_users(client, db, org_a, login):
    """Role is enforced, not just authentication."""
    from app.core.security import hash_password
    from app.models import User
    from app.models.enums import UserRole

    with context.acting_as(org_a.id):
        db.add(
            User(
                org_id=org_a.id,
                email="junior@acmerealty.in",
                password_hash=hash_password("Sup3r-Secret-Pass!"),
                full_name="Junior Agent",
                role=UserRole.AGENT,
            )
        )
        await db.commit()

    headers = await login("acme-realty", "junior@acmerealty.in")
    response = await client.post(
        "/v1/auth/users",
        headers=headers,
        json={
            "email": "new@acmerealty.in",
            "full_name": "New Person",
            "password": "another-long-password",
            "role": "agent",
        },
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "insufficient_role"


async def test_validation_errors_do_not_echo_submitted_values(client, org_a, user_a, login):
    """Error details must not reflect personal data back to the caller."""
    headers = await login("acme-realty", "agent@acmerealty.in")
    response = await client.post(
        "/v1/leads",
        headers=headers,
        json={"email": "definitely-not-an-email", "phone": "+919800000222"},
    )
    assert response.status_code == 422
    body = response.text
    assert "definitely-not-an-email" not in body
    assert response.json()["error"]["code"] == "validation_error"


async def test_every_response_carries_a_request_id(client, org_a, user_a, login):
    headers = await login("acme-realty", "agent@acmerealty.in")
    response = await client.get("/v1/auth/me", headers=headers)
    assert response.headers.get("x-request-id")


async def test_inbound_request_id_is_preserved(client):
    response = await client.get("/health/live", headers={"X-Request-ID": "trace-me-123"})
    assert response.headers["x-request-id"] == "trace-me-123"
