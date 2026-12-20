"""The invariant everything else rests on: one tenant cannot see another's rows.

These tests deliberately use plain ORM queries with no ``WHERE org_id``
clause. If isolation regresses, they fail.
"""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy import func, select

from app.core import context
from app.core.errors import ForbiddenError, TenantResolutionError
from app.models import Lead, Property
from app.models.enums import LeadSource
from tests.conftest import make_property


@pytest.fixture
async def listings(db, org_a, org_b):
    """Three listings for Acme, one for Rival."""
    with context.unscoped():
        db.add_all(
            [
                make_property(org_a, "ACME-1", price=5_000_000.0),
                make_property(org_a, "ACME-2", price=7_500_000.0),
                make_property(org_a, "ACME-3", price=12_000_000.0),
                make_property(org_b, "RIVAL-1", price=6_000_000.0),
            ]
        )
        await db.commit()


async def test_select_returns_only_current_tenant(db, org_a, listings):
    with context.acting_as(org_a.id):
        result = await db.execute(select(Property))
        refs = sorted(p.reference_code for p in result.scalars())
    assert refs == ["ACME-1", "ACME-2", "ACME-3"]


async def test_other_tenant_sees_its_own_rows_only(db, org_b, listings):
    with context.acting_as(org_b.id):
        result = await db.execute(select(Property))
        refs = [p.reference_code for p in result.scalars()]
    assert refs == ["RIVAL-1"]


async def test_aggregates_are_scoped_too(db, org_a, org_b, listings):
    """A COUNT that bypassed the filter would silently leak volume."""
    with context.acting_as(org_a.id):
        count_a = await db.scalar(select(func.count()).select_from(Property))
    with context.acting_as(org_b.id):
        count_b = await db.scalar(select(func.count()).select_from(Property))
    assert (count_a, count_b) == (3, 1)


async def test_fetching_another_tenants_row_by_id_returns_nothing(db, org_a, org_b, listings):
    """Knowing the primary key is not enough — the guessing attack fails."""
    with context.unscoped():
        rival = await db.scalar(select(Property).where(Property.reference_code == "RIVAL-1"))
        rival_id = rival.id

    with context.acting_as(org_a.id):
        found = await db.scalar(select(Property).where(Property.id == rival_id))
    assert found is None


async def test_no_tenant_in_context_returns_nothing(db, listings):
    """Fails closed: forgetting to bind a tenant yields zero rows, not all rows."""
    result = await db.execute(select(Property))
    assert result.scalars().all() == []


async def test_insert_is_stamped_with_current_tenant(db, org_a):
    with context.acting_as(org_a.id):
        lead = Lead(full_name="Asha Rao", phone="+919800000001", source=LeadSource.WEB_CHAT)
        db.add(lead)
        await db.commit()
        assert lead.org_id == org_a.id


async def test_insert_without_tenant_is_refused(db):
    lead = Lead(full_name="Nobody", phone="+919800000002")
    db.add(lead)
    with pytest.raises(TenantResolutionError):
        await db.commit()


async def test_insert_for_another_tenant_is_refused(db, org_a, org_b):
    """Even an explicit org_id cannot be used to write into another tenant."""
    with context.acting_as(org_a.id):
        lead = Lead(org_id=org_b.id, full_name="Smuggled", phone="+919800000003")
        db.add(lead)
        with pytest.raises(ForbiddenError):
            await db.commit()


async def test_updating_another_tenants_row_is_refused(db, org_a, org_b, listings):
    with context.unscoped():
        rival = await db.scalar(select(Property).where(Property.reference_code == "RIVAL-1"))

    with context.acting_as(org_a.id):
        rival.price = 1.0
        with pytest.raises(ForbiddenError):
            await db.commit()
    await db.rollback()


async def test_deleting_another_tenants_row_is_refused(db, org_a, org_b, listings):
    with context.unscoped():
        rival = await db.scalar(select(Property).where(Property.reference_code == "RIVAL-1"))

    with context.acting_as(org_a.id):
        await db.delete(rival)
        with pytest.raises(ForbiddenError):
            await db.commit()
    await db.rollback()


async def test_unscoped_is_explicit_and_scoped_again_after(db, org_a, org_b, listings):
    with context.unscoped():
        total = await db.scalar(select(func.count()).select_from(Property))
    assert total == 4

    with context.acting_as(org_a.id):
        scoped = await db.scalar(select(func.count()).select_from(Property))
    assert scoped == 3


async def test_unknown_tenant_sees_nothing(db, listings):
    with context.acting_as(uuid.uuid4()):
        result = await db.execute(select(Property))
    assert result.scalars().all() == []
