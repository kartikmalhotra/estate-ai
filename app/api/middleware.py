"""Cross-cutting HTTP middleware: request identity, access logs, metrics."""

from __future__ import annotations

import time
import uuid
from collections.abc import Awaitable, Callable

from prometheus_client import Counter, Histogram
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.core.context import current_org_id, set_request_id
from app.core.logging import get_logger

logger = get_logger(__name__)

REQUEST_COUNT = Counter(
    "estate_http_requests_total",
    "HTTP requests handled.",
    labelnames=("method", "route", "status"),
)
REQUEST_LATENCY = Histogram(
    "estate_http_request_duration_seconds",
    "HTTP request duration.",
    labelnames=("method", "route"),
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assign a request id and make it visible in logs and responses.

    An inbound ``X-Request-ID`` is honoured so a trace can be followed across
    a proxy or a client retry; otherwise one is minted here.
    """

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        incoming = request.headers.get("x-request-id", "").strip()
        request_id = incoming[:64] if incoming else uuid.uuid4().hex
        token = set_request_id(request_id)
        request.state.request_id = request_id
        try:
            response = await call_next(request)
        finally:
            # Reset so a pooled worker task does not inherit this id.
            from app.core.context import _request_id

            _request_id.reset(token)
        response.headers["x-request-id"] = request_id
        return response


class AccessLogMiddleware(BaseHTTPMiddleware):
    """One structured line per request, plus Prometheus series.

    The route *template* is used as the metric label, never the raw path, so
    that ``/v1/leads/{lead_id}`` is one series instead of one per lead.
    """

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            elapsed = time.perf_counter() - started
            route = request.scope.get("route")
            template = getattr(route, "path", None) or "unmatched"
            REQUEST_COUNT.labels(request.method, template, str(status)).inc()
            REQUEST_LATENCY.labels(request.method, template).observe(elapsed)
            # Health probes would otherwise dominate the log volume.
            if not template.startswith("/health"):
                logger.info(
                    "http.request",
                    method=request.method,
                    path=request.url.path,
                    route=template,
                    status=status,
                    duration_ms=round(elapsed * 1000, 2),
                    org_id=str(current_org_id()) if current_org_id() else None,
                )
