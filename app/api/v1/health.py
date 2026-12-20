"""Liveness, readiness and metrics.

Separated deliberately: a liveness probe that checks dependencies will
restart a healthy pod during a database blip, which turns a brief outage into
a crash loop.
"""

from __future__ import annotations

from fastapi import APIRouter, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text

from app import __version__
from app.core.config import settings
from app.core.logging import get_logger
from app.db.session import get_session_factory

router = APIRouter(tags=["health"])
logger = get_logger(__name__)


@router.get("/health/live", summary="Process is running")
async def live() -> dict[str, str]:
    """Checks nothing but the process itself, by design."""
    return {"status": "ok", "version": __version__}


@router.get("/health/ready", summary="Dependencies are reachable")
async def ready(response: Response) -> dict[str, object]:
    """Reports each dependency; returns 503 if a required one is down."""
    checks: dict[str, str] = {}

    try:
        factory = get_session_factory()
        async with factory() as session:
            await session.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as exc:
        logger.warning("health.database_unreachable", error=str(exc))
        checks["database"] = "unavailable"

    # The model provider is checked lazily: calling it on every probe would
    # cost real money on a hosted API and add latency to the probe itself.
    checks["llm_provider"] = settings.llm_provider

    degraded = checks["database"] != "ok"
    if degraded:
        response.status_code = 503
    return {
        "status": "degraded" if degraded else "ok",
        "version": __version__,
        "environment": settings.environment,
        "checks": checks,
    }


@router.get("/health", include_in_schema=False)
async def health_alias() -> dict[str, str]:
    """Kept because the prototype exposed /health and clients may still call it."""
    return {"status": "ok", "version": __version__}


@router.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
