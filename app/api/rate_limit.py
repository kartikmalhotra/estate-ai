"""Request rate limiting, backed by Redis.

Fails open. A limiter that rejects traffic when its own backing store is
unreachable converts a Redis blip into a full outage, which is a worse failure
than briefly allowing more requests than intended.
"""

from __future__ import annotations

import time

import redis.asyncio as redis

from app.core.config import settings
from app.core.errors import RateLimitError
from app.core.logging import get_logger

logger = get_logger(__name__)

_client: redis.Redis | None = None

# Fixed window, as a sorted set of request timestamps per key. A sliding
# window costs one more round trip than a counter but does not let a caller
# spend a whole minute's budget twice across a window boundary.
_SLIDING_WINDOW_SECONDS = 60


def get_redis() -> redis.Redis:
    global _client
    if _client is None:
        _client = redis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
    return _client


async def close_redis() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
    _client = None


async def enforce(key: str, limit: int, *, window_seconds: int = _SLIDING_WINDOW_SECONDS) -> None:
    """Raise :class:`RateLimitError` if ``key`` has exceeded ``limit``."""
    if not settings.rate_limit_enabled or limit <= 0:
        return

    now = time.time()
    cutoff = now - window_seconds
    redis_key = f"ratelimit:{key}"

    try:
        client = get_redis()
        pipe = client.pipeline()
        pipe.zremrangebyscore(redis_key, 0, cutoff)
        pipe.zcard(redis_key)
        pipe.zadd(redis_key, {f"{now}:{id(now)}": now})
        pipe.expire(redis_key, window_seconds + 1)
        _, used, _, _ = await pipe.execute()
    except Exception as exc:
        logger.warning("rate_limit.backend_unavailable", error=str(exc))
        return

    if used >= limit:
        retry_after = window_seconds
        logger.info("rate_limit.exceeded", key=key, limit=limit, used=used)
        raise RateLimitError(retry_after_seconds=retry_after)
