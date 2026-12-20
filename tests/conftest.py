"""Shared test fixtures.

The environment is configured before any ``app`` module is imported, because
settings are read once at import time. Tests run against a temporary SQLite
file so the suite needs no running services.
"""

from __future__ import annotations

import os
import pathlib
import tempfile
import uuid

_TMP_DIR = pathlib.Path(tempfile.mkdtemp(prefix="estate-ai-tests-"))
os.environ.update(
    ENVIRONMENT="test",
    DATABASE_URL=f"sqlite+aiosqlite:///{_TMP_DIR / 'test.db'}",
    SECRET_KEY="test-secret-key-not-used-anywhere-real",
    LOG_JSON="false",
    LOG_LEVEL="WARNING",
    RATE_LIMIT_ENABLED="false",
    EMBEDDING_PROVIDER="none",
    LLM_PROVIDER="anthropic",
    ANTHROPIC_API_KEY="test-key",
    DOCUMENT_STORAGE_DIR=str(_TMP_DIR / "documents"),
)

import httpx  # noqa: E402
import pytest_asyncio  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402

from app.core import context  # noqa: E402
from app.core.security import hash_password  # noqa: E402
from app.db.base import Base  # noqa: E402
from app.db.session import dispose_engine, get_engine, get_session_factory  # noqa: E402
from app.models import Organization, Property, User  # noqa: E402
from app.models.enums import (  # noqa: E402
    ListingType,
    OrgStatus,
    PropertyStatus,
    PropertyType,
    UserRole,
)


@pytest_asyncio.fixture(scope="session", autouse=True)
async def _schema():
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    await dispose_engine()


@pytest_asyncio.fixture
async def db(_schema) -> AsyncSession:
    """A session with no tenant bound — the caller chooses who it acts as."""
    factory = get_session_factory()
    async with factory() as session:
        yield session


@pytest_asyncio.fixture(autouse=True)
async def _clean_tables(_schema):
    """Truncate between tests so ordering never matters."""
    yield
    engine = get_engine()
    async with engine.begin() as conn:
        for table in reversed(Base.metadata.sorted_tables):
            await conn.exec_driver_sql(f'DELETE FROM "{table.name}"')


def _make_org(slug: str, name: str) -> Organization:
    return Organization(
        id=uuid.uuid4(),
        name=name,
        slug=slug,
        status=OrgStatus.ACTIVE,
        primary_city="Pune",
        settings={},
    )


@pytest_asyncio.fixture
async def org_a(db: AsyncSession) -> Organization:
    org = _make_org("acme-realty", "Acme Realty")
    db.add(org)
    await db.commit()
    return org


@pytest_asyncio.fixture
async def org_b(db: AsyncSession) -> Organization:
    org = _make_org("rival-homes", "Rival Homes")
    db.add(org)
    await db.commit()
    return org


def _make_user(org: Organization, email: str, role: UserRole) -> User:
    return User(
        id=uuid.uuid4(),
        org_id=org.id,
        email=email,
        password_hash=hash_password("Sup3r-Secret-Pass!"),
        full_name="Test Agent",
        role=role,
        is_active=True,
    )


@pytest_asyncio.fixture
async def user_a(db: AsyncSession, org_a: Organization) -> User:
    with context.acting_as(org_a.id):
        user = _make_user(org_a, "agent@acmerealty.in", UserRole.ADMIN)
        db.add(user)
        await db.commit()
    return user


@pytest_asyncio.fixture
async def user_b(db: AsyncSession, org_b: Organization) -> User:
    with context.acting_as(org_b.id):
        user = _make_user(org_b, "agent@rivalhomes.in", UserRole.ADMIN)
        db.add(user)
        await db.commit()
    return user


def make_property(org: Organization, ref: str, **overrides) -> Property:
    """Build a listing with sane defaults; override only what the test cares about."""
    defaults = dict(
        id=uuid.uuid4(),
        org_id=org.id,
        reference_code=ref,
        title=f"Listing {ref}",
        description="A pleasant home.",
        property_type=PropertyType.APARTMENT,
        listing_type=ListingType.SALE,
        status=PropertyStatus.AVAILABLE,
        price=9_500_000.0,
        area_sqft=1100.0,
        bedrooms=2,
        bathrooms=2,
        city="Pune",
        locality="Baner",
        amenities=[],
        proximity={},
        search_document=f"Listing {ref} Pune Baner",
    )
    return Property(**{**defaults, **overrides})


# --- HTTP client -----------------------------------------------------------


@pytest_asyncio.fixture
async def app(_schema):
    """The real application, with its own DB dependency pointed at the test engine."""
    from app.api.deps import reset_gateway
    from app.main import create_app

    reset_gateway()
    application = create_app()
    yield application
    reset_gateway()


@pytest_asyncio.fixture
async def client(app) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://estate.test") as http:
        yield http


@pytest_asyncio.fixture
async def api_key_for(db):
    """Mint a usable API key for an organisation, returning the plaintext."""
    from app.core.security import generate_api_key
    from app.models import ApiKey

    async def _make(org, *, scopes: list[str] | None = None) -> str:
        secret, prefix, key_hash = generate_api_key()
        with context.acting_as(org.id):
            db.add(
                ApiKey(
                    org_id=org.id,
                    name="test-key",
                    prefix=prefix,
                    key_hash=key_hash,
                    scopes=scopes if scopes is not None else ["chat:write", "properties:read"],
                )
            )
            await db.commit()
        return secret

    return _make


@pytest_asyncio.fixture
async def login(client):
    """Sign in and return the bearer headers."""

    async def _login(org_slug: str, email: str, password: str = "Sup3r-Secret-Pass!") -> dict:
        response = await client.post(
            "/v1/auth/login",
            json={"org_slug": org_slug, "email": email, "password": password},
        )
        assert response.status_code == 200, response.text
        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    return _login
