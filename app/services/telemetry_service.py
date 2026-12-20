"""Recording model spend, and the aggregations the cost dashboard reads.

Telemetry is written on its own session rather than the request's. If a
request fails and rolls back, the tokens were still spent and the bill will
still arrive — losing that record is how cost reporting quietly drifts away
from the invoice.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any
from typing import cast as as_type

from sqlalchemy import Float, case, cast, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.context import current_org_id
from app.core.logging import get_logger
from app.db.session import session_scope
from app.llm.gateway import CallRecord
from app.models import LLMCall

logger = get_logger(__name__)


class DatabaseTelemetrySink:
    """Persists one row per model call."""

    async def record(self, record: CallRecord) -> None:
        org_id = current_org_id()
        if org_id is None:
            # A call made outside any tenant — a script or a health probe.
            # Nothing to attribute it to, so it is logged rather than stored.
            logger.debug(
                "llm.call_untenanted",
                purpose=str(record.purpose),
                model=record.model,
                cost_usd=record.cost_usd,
                success=record.success,
            )
            return

        async with session_scope() as session:
            session.add(
                LLMCall(
                    org_id=org_id,
                    purpose=record.purpose,
                    provider=record.provider,
                    model=record.model,
                    prompt_tokens=record.usage.prompt_tokens,
                    completion_tokens=record.usage.completion_tokens,
                    cached_tokens=record.usage.cached_tokens,
                    cost_usd=record.cost_usd,
                    latency_ms=record.latency_ms,
                    tool_iterations=record.tool_iterations,
                    success=record.success,
                    error_code=record.error_code,
                    error_detail=record.error_detail,
                    fell_back_from=record.fell_back_from,
                    conversation_id=record.conversation_id,
                    document_id=record.document_id,
                    lead_id=record.lead_id,
                    request_id=record.request_id,
                    extra=dict(record.extra),
                )
            )


# --- Dashboard queries -----------------------------------------------------


def _percentile_latency(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round(fraction * (len(ordered) - 1))))
    return ordered[index]


async def spend_summary(
    db: AsyncSession, *, since: dt.datetime | None = None, until: dt.datetime | None = None
) -> dict[str, Any]:
    """Totals for the window: calls, tokens, cost, latency and failure rate."""
    since = since or dt.datetime.now(dt.UTC) - dt.timedelta(days=30)
    until = until or dt.datetime.now(dt.UTC)
    window = (LLMCall.created_at >= since, LLMCall.created_at <= until)

    totals = (
        await db.execute(
            select(
                func.count(LLMCall.id),
                func.coalesce(func.sum(LLMCall.prompt_tokens), 0),
                func.coalesce(func.sum(LLMCall.completion_tokens), 0),
                func.coalesce(func.sum(LLMCall.cached_tokens), 0),
                func.coalesce(func.sum(LLMCall.cost_usd), 0.0),
                func.coalesce(
                    func.sum(cast(case((LLMCall.success.is_(False), 1), else_=0), Float)), 0.0
                ),
                func.coalesce(func.avg(LLMCall.latency_ms), 0.0),
            ).where(*window)
        )
    ).one()

    # SQLAlchemy types aggregate results as ``object``; convert once, here,
    # rather than at each use below.
    calls = int(as_type(int, totals[0]))
    prompt_tokens = int(as_type(int, totals[1]))
    completion_tokens = int(as_type(int, totals[2]))
    cached = int(as_type(int, totals[3]))
    cost = float(as_type(float, totals[4]))
    failures = float(as_type(float, totals[5]))
    avg_latency = float(as_type(float, totals[6]) or 0.0)
    latencies = list(
        await db.scalars(select(LLMCall.latency_ms).where(*window, LLMCall.success.is_(True)))
    )

    return {
        "window": {"since": since.isoformat(), "until": until.isoformat()},
        "calls": calls,
        "failures": int(failures),
        "failure_rate": round(failures / calls, 4) if calls else 0.0,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached,
        "total_tokens": prompt_tokens + completion_tokens,
        "cost_usd": round(cost, 4),
        "mean_latency_ms": int(avg_latency),
        "p50_latency_ms": _percentile_latency(latencies, 0.50),
        "p95_latency_ms": _percentile_latency(latencies, 0.95),
        "p99_latency_ms": _percentile_latency(latencies, 0.99),
    }


async def spend_by(
    db: AsyncSession,
    column: Any,
    *,
    since: dt.datetime | None = None,
    until: dt.datetime | None = None,
) -> list[dict[str, Any]]:
    """Group spend by purpose, provider or model — whichever column is given."""
    since = since or dt.datetime.now(dt.UTC) - dt.timedelta(days=30)
    until = until or dt.datetime.now(dt.UTC)

    rows = (
        await db.execute(
            select(
                column,
                func.count(LLMCall.id),
                func.coalesce(func.sum(LLMCall.cost_usd), 0.0),
                func.coalesce(func.sum(LLMCall.prompt_tokens + LLMCall.completion_tokens), 0),
                func.coalesce(func.avg(LLMCall.latency_ms), 0.0),
                func.coalesce(
                    func.sum(cast(case((LLMCall.success.is_(False), 1), else_=0), Float)), 0.0
                ),
            )
            .where(LLMCall.created_at >= since, LLMCall.created_at <= until)
            .group_by(column)
            .order_by(func.sum(LLMCall.cost_usd).desc())
        )
    ).all()

    summary: list[dict[str, Any]] = []
    for row in rows:
        # SQLAlchemy types aggregate results as ``object``.
        key = row[0]
        calls = int(as_type(int, row[1]))
        cost = float(as_type(float, row[2]))
        tokens = int(as_type(int, row[3]))
        latency = float(as_type(float, row[4]) or 0.0)
        failures = int(as_type(float, row[5]))
        summary.append(
            {
                "key": str(key),
                "calls": calls,
                "cost_usd": round(cost, 4),
                "total_tokens": tokens,
                "mean_latency_ms": int(latency),
                "failures": failures,
                "cost_per_call_usd": round(cost / calls, 6) if calls else 0.0,
            }
        )
    return summary


async def daily_spend(db: AsyncSession, *, days: int = 30) -> list[dict[str, Any]]:
    """Cost and volume per day, for the dashboard's trend line."""
    since = dt.datetime.now(dt.UTC) - dt.timedelta(days=days)
    day = func.date(LLMCall.created_at)

    rows = (
        await db.execute(
            select(
                day,
                func.count(LLMCall.id),
                func.coalesce(func.sum(LLMCall.cost_usd), 0.0),
            )
            .where(LLMCall.created_at >= since)
            .group_by(day)
            .order_by(day)
        )
    ).all()
    return [
        {
            "date": str(row[0]),
            "calls": int(as_type(int, row[1])),
            "cost_usd": round(float(as_type(float, row[2])), 4),
        }
        for row in rows
    ]


async def conversation_cost(db: AsyncSession, conversation_id: uuid.UUID) -> dict[str, Any]:
    """What one conversation cost — the unit a brokerage cares about."""
    row = (
        await db.execute(
            select(
                func.count(LLMCall.id),
                func.coalesce(func.sum(LLMCall.cost_usd), 0.0),
                func.coalesce(func.sum(LLMCall.prompt_tokens + LLMCall.completion_tokens), 0),
                func.coalesce(func.sum(LLMCall.latency_ms), 0),
            ).where(LLMCall.conversation_id == conversation_id)
        )
    ).one()
    return {
        "conversation_id": str(conversation_id),
        "calls": int(row[0]),
        "cost_usd": round(float(row[1]), 6),
        "total_tokens": int(row[2]),
        "total_latency_ms": int(row[3]),
    }


async def purpose_breakdown(db: AsyncSession, *, days: int = 30) -> list[dict[str, Any]]:
    return await spend_by(
        db, LLMCall.purpose, since=dt.datetime.now(dt.UTC) - dt.timedelta(days=days)
    )


async def model_breakdown(db: AsyncSession, *, days: int = 30) -> list[dict[str, Any]]:
    return await spend_by(
        db, LLMCall.model, since=dt.datetime.now(dt.UTC) - dt.timedelta(days=days)
    )


async def recent_failures(db: AsyncSession, *, limit: int = 20) -> list[dict[str, Any]]:
    """The most recent failed calls, for diagnosing a spike."""
    rows = list(
        await db.scalars(
            select(LLMCall)
            .where(LLMCall.success.is_(False))
            .order_by(LLMCall.created_at.desc())
            .limit(limit)
        )
    )
    return [
        {
            "created_at": row.created_at.isoformat(),
            "purpose": str(row.purpose),
            "provider": row.provider,
            "model": row.model,
            "error_code": row.error_code,
            "error_detail": (row.error_detail or "")[:200],
            "request_id": row.request_id,
        }
        for row in rows
    ]
