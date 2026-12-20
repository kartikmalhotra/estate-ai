"""Async engine and session lifecycle."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import settings
from app.core.context import current_org_id, unscoped

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def _engine_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {"echo": settings.db_echo, "pool_pre_ping": True}
    if settings.is_sqlite:
        # SQLite has no server-side pool to size, and tests share one connection.
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        kwargs |= {
            "pool_size": settings.db_pool_size,
            "max_overflow": settings.db_max_overflow,
            "pool_recycle": 1800,
        }
    return kwargs


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        _engine = create_async_engine(settings.database_url, **_engine_kwargs())
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=get_engine(),
            class_=AsyncSession,
            autoflush=False,
            expire_on_commit=False,
        )
    return _session_factory


async def _bind_tenant_guc(session: AsyncSession) -> None:
    """Mirror the context tenant into a Postgres GUC for row-level security.

    The ORM already filters reads; this makes the database enforce it too, so
    a raw SQL query written later is still contained. ``set_config`` is used
    rather than ``SET LOCAL`` because it accepts a bound parameter.
    """
    if not settings.is_postgres:
        return
    org_id = current_org_id()
    await session.execute(
        text("SELECT set_config('app.current_org_id', :org_id, true)"),
        {"org_id": str(org_id) if org_id else ""},
    )


async def get_db() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency: one session per request, rolled back on failure."""
    factory = get_session_factory()
    async with factory() as session:
        await _bind_tenant_guc(session)
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


@asynccontextmanager
async def session_scope() -> AsyncIterator[AsyncSession]:
    """Transactional session for workers, scripts and tests."""
    factory = get_session_factory()
    async with factory() as session:
        await _bind_tenant_guc(session)
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


@asynccontextmanager
async def platform_session() -> AsyncIterator[AsyncSession]:
    """A session that deliberately spans every tenant.

    Used by the background worker, which scans due work across all tenants in
    one query, and by platform reporting. It lifts both guards at once — the
    ORM filter via ``unscoped()`` and the database policies via the
    ``app.bypass_rls`` setting — because lifting only one would silently
    return nothing and look like "no work to do".

    Everything inside must scope by hand. Prefer ``session_scope`` with
    ``acting_as`` whenever the tenant is known.
    """
    factory = get_session_factory()
    async with factory() as session:
        if settings.is_postgres:
            # Session-level, not transaction-local: the worker commits between
            # units of work and must stay unscoped across them.
            await session.execute(text("SELECT set_config('app.bypass_rls', 'on', false)"))
        with unscoped():
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise


async def dispose_engine() -> None:
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _session_factory = None
