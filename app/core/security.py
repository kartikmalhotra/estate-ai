"""Password hashing, API key handling and JWT issue/verify."""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import secrets
import uuid
from dataclasses import dataclass
from typing import Any, Literal

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError

from app.core.config import settings
from app.core.errors import AuthenticationError

_hasher = PasswordHasher()

TokenType = Literal["access", "refresh"]
API_KEY_PREFIX = "eak"


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        _hasher.verify(password_hash, password)
    except (VerifyMismatchError, InvalidHashError, ValueError):
        return False
    return True


def password_needs_rehash(password_hash: str) -> bool:
    try:
        return _hasher.check_needs_rehash(password_hash)
    except (InvalidHashError, ValueError):
        return True


def generate_api_key() -> tuple[str, str, str]:
    """Return ``(plaintext, lookup_prefix, hash)`` for a new API key.

    The plaintext is shown to the caller exactly once. We store only a hash,
    plus a short non-secret prefix so a key can be identified in a list and
    looked up in one indexed query instead of hashing every row.
    """
    raw = secrets.token_urlsafe(32)
    plaintext = f"{API_KEY_PREFIX}_{raw}"
    return plaintext, plaintext[: len(API_KEY_PREFIX) + 9], hash_api_key(plaintext)


def hash_api_key(plaintext: str) -> str:
    """Keyed digest — fast enough to check per request, useless if the DB leaks."""
    return hmac.new(
        settings.secret_key.encode("utf-8"), plaintext.encode("utf-8"), hashlib.sha256
    ).hexdigest()


def api_key_lookup_prefix(plaintext: str) -> str:
    return plaintext[: len(API_KEY_PREFIX) + 9]


def constant_time_equals(left: str, right: str) -> bool:
    return hmac.compare_digest(left, right)


@dataclass(slots=True)
class TokenClaims:
    subject: uuid.UUID
    org_id: uuid.UUID
    role: str
    token_type: TokenType
    expires_at: dt.datetime
    jti: str


def create_token(
    *,
    subject: uuid.UUID,
    org_id: uuid.UUID,
    role: str,
    token_type: TokenType = "access",
    extra_claims: dict[str, Any] | None = None,
) -> str:
    now = dt.datetime.now(dt.UTC)
    ttl = (
        settings.access_token_ttl_seconds
        if token_type == "access"
        else settings.refresh_token_ttl_seconds
    )
    payload: dict[str, Any] = {
        "sub": str(subject),
        "org": str(org_id),
        "role": role,
        "typ": token_type,
        "iat": int(now.timestamp()),
        "exp": int((now + dt.timedelta(seconds=ttl)).timestamp()),
        "jti": secrets.token_urlsafe(16),
        "iss": settings.service_name,
    }
    if extra_claims:
        payload.update(extra_claims)
    return jwt.encode(payload, settings.secret_key, algorithm=settings.jwt_algorithm)


def decode_token(token: str, *, expected_type: TokenType | None = None) -> TokenClaims:
    try:
        payload = jwt.decode(
            token,
            settings.secret_key,
            algorithms=[settings.jwt_algorithm],
            issuer=settings.service_name,
            options={"require": ["exp", "sub", "org", "typ"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("The access token has expired.", code="token_expired") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError("The access token is invalid.", code="token_invalid") from exc

    token_type = payload["typ"]
    if expected_type is not None and token_type != expected_type:
        raise AuthenticationError(
            f"Expected a {expected_type} token.", code="token_wrong_type"
        )

    try:
        subject = uuid.UUID(payload["sub"])
        org_id = uuid.UUID(payload["org"])
    except (ValueError, TypeError) as exc:
        raise AuthenticationError("The token subject is malformed.", code="token_invalid") from exc

    return TokenClaims(
        subject=subject,
        org_id=org_id,
        role=payload.get("role", "viewer"),
        token_type=token_type,
        expires_at=dt.datetime.fromtimestamp(payload["exp"], tz=dt.UTC),
        jti=payload.get("jti", ""),
    )
