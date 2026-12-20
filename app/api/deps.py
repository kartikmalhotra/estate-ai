"""Request dependencies: who is calling, for which tenant, and may they.

Two credential types are supported. Staff use a bearer JWT from the login
endpoint. Server-to-server callers and the public chat widget use an API key,
which identifies an organisation but no user. Both resolve to a
:class:`Principal`, and both bind the tenant into the request context before
any query runs.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Header, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.rate_limit import enforce
from app.core.config import settings
from app.core.context import set_principal
from app.core.errors import AuthenticationError, ForbiddenError, NotFoundError
from app.core.logging import get_logger
from app.core.security import (
    api_key_lookup_prefix,
    constant_time_equals,
    decode_token,
    hash_api_key,
)
from app.db.session import get_db, platform_session
from app.llm.gateway import LLMGateway, build_gateway
from app.models import ApiKey, Organization, User
from app.models.enums import ROLE_RANK, UserRole

logger = get_logger(__name__)

# auto_error=False so a missing header can be combined with API-key auth
# instead of short-circuiting into a 403 from the security scheme.
bearer_scheme = HTTPBearer(auto_error=False)

Db = Annotated[AsyncSession, Depends(get_db)]


@dataclass(slots=True)
class Principal:
    """The authenticated caller."""

    org_id: uuid.UUID
    organization: Organization
    user: User | None = None
    api_key: ApiKey | None = None
    scopes: tuple[str, ...] = ()

    @property
    def role(self) -> UserRole:
        return self.user.role if self.user else UserRole.VIEWER

    @property
    def user_id(self) -> uuid.UUID | None:
        return self.user.id if self.user else None

    @property
    def label(self) -> str:
        if self.user:
            return self.user.email
        return f"api-key:{self.api_key.prefix}" if self.api_key else "anonymous"

    def has_scope(self, scope: str) -> bool:
        # A staff token carries no scopes; its role governs instead.
        return self.user is not None or scope in self.scopes


async def _load_organization(org_id: uuid.UUID) -> Organization:
    """Fetch the tenant on a platform session.

    Resolving which tenant a request belongs to is necessarily a cross-tenant
    read, and it happens before any tenant is bound.
    """
    async with platform_session() as session:
        org = await session.scalar(select(Organization).where(Organization.id == org_id))
        if org is None:
            raise AuthenticationError("Unknown organisation.", code="org_not_found")
        if not org.is_active:
            raise ForbiddenError(
                f"This organisation is {org.status}.", code="org_inactive"
            )
        # Detached from its session; only read as plain data from here.
        session.expunge(org)
        return org


async def _principal_from_token(token: str) -> Principal:
    claims = decode_token(token, expected_type="access")
    organization = await _load_organization(claims.org_id)

    async with platform_session() as session:
        user = await session.scalar(select(User).where(User.id == claims.subject))
        if user is None or not user.is_active:
            raise AuthenticationError("This account is no longer active.", code="user_inactive")
        if user.org_id != claims.org_id:
            # Should be impossible, but a token that claims the wrong tenant
            # is exactly the thing never to trust.
            raise ForbiddenError("Token does not match the account's organisation.")
        # Password change or forced logout invalidates older tokens.
        if user.tokens_valid_from and claims.expires_at:
            issued_before = claims.expires_at - dt.timedelta(
                seconds=settings.access_token_ttl_seconds
            )
            if issued_before < user.tokens_valid_from:
                raise AuthenticationError(
                    "This session has been signed out.", code="token_revoked"
                )
        session.expunge(user)

    return Principal(org_id=organization.id, organization=organization, user=user)


async def _principal_from_api_key(raw_key: str) -> Principal:
    prefix = api_key_lookup_prefix(raw_key)
    digest = hash_api_key(raw_key)

    async with platform_session() as session:
        candidates = list(await session.scalars(select(ApiKey).where(ApiKey.prefix == prefix)))
        match = next(
            (k for k in candidates if constant_time_equals(k.key_hash, digest)), None
        )
        if match is None:
            raise AuthenticationError("Invalid API key.", code="api_key_invalid")
        if not match.is_usable:
            raise AuthenticationError(
                "This API key has been revoked or has expired.", code="api_key_inactive"
            )
        match.last_used_at = dt.datetime.now(dt.UTC)
        org_id = match.org_id
        scopes = tuple(match.scopes or [])
        session.expunge(match)

    organization = await _load_organization(org_id)
    return Principal(
        org_id=org_id, organization=organization, api_key=match, scopes=scopes
    )


async def get_principal(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)] = None,
    api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> Principal:
    """Authenticate the caller and bind their tenant for this request."""
    if credentials and credentials.credentials:
        principal = await _principal_from_token(credentials.credentials)
    elif api_key:
        principal = await _principal_from_api_key(api_key.strip())
    else:
        raise AuthenticationError(
            "Provide a bearer token or an X-API-Key header.", code="credentials_missing"
        )

    # Everything downstream — including the ORM's tenant filter and the
    # PostgreSQL row-level security setting — reads this.
    set_principal(principal.org_id, principal.user_id)
    request.state.principal = principal

    await enforce(
        f"api:{principal.org_id}:{principal.label}",
        settings.rate_limit_api_per_minute,
    )
    return principal


CurrentPrincipal = Annotated[Principal, Depends(get_principal)]


def require_role(minimum: UserRole):
    """Dependency factory enforcing a minimum staff role."""

    async def dependency(principal: CurrentPrincipal) -> Principal:
        if principal.user is None:
            raise ForbiddenError(
                "This endpoint requires a signed-in user, not an API key.",
                code="user_required",
            )
        if ROLE_RANK.get(principal.role, -1) < ROLE_RANK[minimum]:
            raise ForbiddenError(
                f"This action requires the {minimum} role or higher.",
                code="insufficient_role",
            )
        return principal

    return dependency


def require_scope(scope: str):
    """Dependency factory enforcing an API-key scope."""

    async def dependency(principal: CurrentPrincipal) -> Principal:
        if not principal.has_scope(scope):
            raise ForbiddenError(
                f"This API key lacks the '{scope}' scope.", code="insufficient_scope"
            )
        return principal

    return dependency


RequireAgent = Annotated[Principal, Depends(require_role(UserRole.AGENT))]
RequireManager = Annotated[Principal, Depends(require_role(UserRole.MANAGER))]
RequireAdmin = Annotated[Principal, Depends(require_role(UserRole.ADMIN))]


async def get_organization(principal: CurrentPrincipal, db: Db) -> Organization:
    """The caller's organisation, attached to the request session."""
    org = await db.scalar(
        select(Organization).where(Organization.id == principal.org_id)
    )
    if org is None:
        raise NotFoundError("Organisation not found.")
    return org


CurrentOrg = Annotated[Organization, Depends(get_organization)]


_gateway: LLMGateway | None = None


async def get_gateway() -> LLMGateway:
    """The shared model gateway.

    Built once per process: providers hold HTTP connection pools that should
    not be recreated per request.
    """
    global _gateway
    if _gateway is None:
        from app.services.telemetry_service import DatabaseTelemetrySink

        _gateway = build_gateway(sink=DatabaseTelemetrySink())
    return _gateway


Gateway = Annotated[LLMGateway, Depends(get_gateway)]


def reset_gateway() -> None:
    """Drop the cached gateway. Used by tests that swap providers."""
    global _gateway
    _gateway = None
