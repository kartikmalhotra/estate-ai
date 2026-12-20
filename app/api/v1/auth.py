"""Sign-in, token refresh, staff accounts and API keys."""

from __future__ import annotations

import datetime as dt
import uuid

from fastapi import APIRouter, status
from sqlalchemy import func, select

from app.api.deps import CurrentPrincipal, Db, RequireAdmin
from app.api.rate_limit import enforce
from app.core.config import settings
from app.core.context import acting_as
from app.core.errors import AuthenticationError, ConflictError, NotFoundError
from app.core.logging import get_logger
from app.core.security import (
    create_token,
    decode_token,
    generate_api_key,
    hash_password,
    password_needs_rehash,
    verify_password,
)
from app.db.session import platform_session
from app.models import ApiKey, Organization, User
from app.models.enums import UserRole
from app.schemas.auth import (
    ApiKeyCreated,
    ApiKeyCreateRequest,
    ApiKeyOut,
    ChangePasswordRequest,
    CreateUserRequest,
    LoginRequest,
    OrganizationOut,
    RefreshRequest,
    TokenPair,
    UserOut,
    WhoAmI,
)
from app.schemas.common import Message

router = APIRouter(prefix="/v1/auth", tags=["auth"])
logger = get_logger(__name__)

# Deliberately vague: distinguishing "no such account" from "wrong password"
# tells an attacker which organisations have which staff.
_INVALID = "Those credentials are not valid."


def _token_pair(user: User) -> TokenPair:
    return TokenPair(
        access_token=create_token(subject=user.id, org_id=user.org_id, role=str(user.role)),
        refresh_token=create_token(
            subject=user.id, org_id=user.org_id, role=str(user.role), token_type="refresh"
        ),
        expires_in=settings.access_token_ttl_seconds,
    )


@router.post("/login", response_model=TokenPair, summary="Exchange credentials for tokens")
async def login(payload: LoginRequest) -> TokenPair:
    # Throttled on the submitted identity, before any database work, so a
    # credential-stuffing run is cheap for us and slow for them.
    await enforce(f"login:{payload.org_slug}:{payload.email.lower()}", limit=10)

    async with platform_session() as session:
        org = await session.scalar(
            select(Organization).where(Organization.slug == payload.org_slug.strip().lower())
        )
        if org is None or not org.is_active:
            raise AuthenticationError(_INVALID)

        user = await session.scalar(
            select(User).where(
                User.org_id == org.id,
                func.lower(User.email) == payload.email.strip().lower(),
            )
        )
        if user is None or not user.is_active:
            # Hash anyway so a missing account does not answer faster than a
            # wrong password and become enumerable by timing.
            hash_password(payload.password)
            raise AuthenticationError(_INVALID)

        if not verify_password(payload.password, user.password_hash):
            logger.info("auth.failed_login", org=org.slug, email=user.email)
            raise AuthenticationError(_INVALID)

        if password_needs_rehash(user.password_hash):
            user.password_hash = hash_password(payload.password)
        user.last_login_at = dt.datetime.now(dt.UTC)
        tokens = _token_pair(user)

    logger.info("auth.login", org=payload.org_slug, email=payload.email)
    return tokens


@router.post("/refresh", response_model=TokenPair, summary="Rotate an expiring session")
async def refresh(payload: RefreshRequest) -> TokenPair:
    claims = decode_token(payload.refresh_token, expected_type="refresh")
    async with platform_session() as session:
        user = await session.scalar(select(User).where(User.id == claims.subject))
        if user is None or not user.is_active or user.org_id != claims.org_id:
            raise AuthenticationError("This session is no longer valid.", code="session_invalid")
        if user.tokens_valid_from and claims.expires_at:
            issued_before = claims.expires_at - dt.timedelta(
                seconds=settings.refresh_token_ttl_seconds
            )
            if issued_before < user.tokens_valid_from:
                raise AuthenticationError(
                    "This session has been signed out.", code="token_revoked"
                )
        return _token_pair(user)


@router.get("/me", response_model=WhoAmI, summary="Who the current credentials belong to")
async def whoami(principal: CurrentPrincipal) -> WhoAmI:
    return WhoAmI(
        organization=OrganizationOut.model_validate(principal.organization),
        user=UserOut.model_validate(principal.user) if principal.user else None,
        api_key_prefix=principal.api_key.prefix if principal.api_key else None,
        scopes=list(principal.scopes),
    )


@router.post(
    "/password",
    response_model=Message,
    summary="Change your own password",
)
async def change_password(payload: ChangePasswordRequest, principal: CurrentPrincipal, db: Db):
    if principal.user is None:
        raise AuthenticationError("Only a signed-in user can change a password.")

    user = await db.scalar(select(User).where(User.id == principal.user.id))
    if user is None:
        raise NotFoundError("Account not found.")
    if not verify_password(payload.current_password, user.password_hash):
        raise AuthenticationError("The current password is not correct.", code="password_invalid")

    user.password_hash = hash_password(payload.new_password)
    # Signs out every other session, which is the point of changing it.
    user.tokens_valid_from = dt.datetime.now(dt.UTC)
    await db.commit()
    return Message(message="Password changed. Other sessions have been signed out.")


# --- Staff administration --------------------------------------------------


@router.get("/users", response_model=list[UserOut], summary="List staff accounts")
async def list_users(principal: RequireAdmin, db: Db) -> list[UserOut]:
    rows = await db.scalars(select(User).order_by(User.full_name))
    return [UserOut.model_validate(row) for row in rows]


@router.post(
    "/users",
    response_model=UserOut,
    status_code=status.HTTP_201_CREATED,
    summary="Create a staff account",
)
async def create_user(payload: CreateUserRequest, principal: RequireAdmin, db: Db) -> UserOut:
    existing = await db.scalar(
        select(User).where(func.lower(User.email) == payload.email.strip().lower())
    )
    if existing is not None:
        raise ConflictError("A user with that email already exists.", code="email_taken")

    # Only an owner may mint another owner.
    if payload.role is UserRole.OWNER and principal.role is not UserRole.OWNER:
        from app.core.errors import ForbiddenError

        raise ForbiddenError("Only an owner can create another owner.")

    user = User(
        org_id=principal.org_id,
        email=payload.email.strip().lower(),
        full_name=payload.full_name.strip(),
        password_hash=hash_password(payload.password),
        role=payload.role,
        phone=payload.phone,
    )
    db.add(user)
    await db.commit()
    logger.info("auth.user_created", email=user.email, role=str(user.role))
    return UserOut.model_validate(user)


@router.post(
    "/users/{user_id}/deactivate",
    response_model=UserOut,
    summary="Deactivate a staff account",
)
async def deactivate_user(user_id: uuid.UUID, principal: RequireAdmin, db: Db) -> UserOut:
    user = await db.scalar(select(User).where(User.id == user_id))
    if user is None:
        raise NotFoundError("User not found.")
    if user.id == principal.user_id:
        raise ConflictError("You cannot deactivate your own account.", code="self_deactivation")

    user.is_active = False
    # Existing tokens stop working immediately, not at expiry.
    user.tokens_valid_from = dt.datetime.now(dt.UTC)
    await db.commit()
    return UserOut.model_validate(user)


# --- API keys ---------------------------------------------------------------


@router.get("/api-keys", response_model=list[ApiKeyOut], summary="List API keys")
async def list_api_keys(principal: RequireAdmin, db: Db) -> list[ApiKeyOut]:
    rows = await db.scalars(select(ApiKey).order_by(ApiKey.created_at.desc()))
    return [ApiKeyOut.model_validate(row) for row in rows]


@router.post(
    "/api-keys",
    response_model=ApiKeyCreated,
    status_code=status.HTTP_201_CREATED,
    summary="Create an API key",
)
async def create_api_key(
    payload: ApiKeyCreateRequest, principal: RequireAdmin, db: Db
) -> ApiKeyCreated:
    secret, prefix, key_hash = generate_api_key()
    expires_at = (
        dt.datetime.now(dt.UTC) + dt.timedelta(days=payload.expires_in_days)
        if payload.expires_in_days
        else None
    )
    key = ApiKey(
        org_id=principal.org_id,
        name=payload.name.strip(),
        prefix=prefix,
        key_hash=key_hash,
        scopes=payload.scopes,
        created_by_id=principal.user_id,
        expires_at=expires_at,
    )
    db.add(key)
    await db.commit()
    logger.info("auth.api_key_created", name=key.name, prefix=key.prefix)
    # The only time the plaintext exists outside the caller's hands.
    return ApiKeyCreated(api_key=ApiKeyOut.model_validate(key), secret=secret)


@router.delete(
    "/api-keys/{key_id}",
    response_model=Message,
    summary="Revoke an API key",
)
async def revoke_api_key(key_id: uuid.UUID, principal: RequireAdmin, db: Db) -> Message:
    key = await db.scalar(select(ApiKey).where(ApiKey.id == key_id))
    if key is None:
        raise NotFoundError("API key not found.")
    if key.revoked_at is None:
        key.revoked_at = dt.datetime.now(dt.UTC)
        await db.commit()
    logger.info("auth.api_key_revoked", prefix=key.prefix)
    return Message(message=f"Key {key.prefix}… revoked.")


async def bootstrap_organization(
    *, name: str, slug: str, owner_email: str, owner_password: str, city: str | None = None
) -> tuple[Organization, User]:
    """Create a tenant and its first owner.

    Not an HTTP endpoint: the first account of a new tenant cannot be
    authenticated by an existing one, so onboarding runs as an operator
    command rather than an open signup route.
    """
    async with platform_session() as session:
        if await session.scalar(select(Organization).where(Organization.slug == slug)):
            raise ConflictError(f"An organisation with slug '{slug}' already exists.")
        org = Organization(id=uuid.uuid4(), name=name, slug=slug, primary_city=city)
        session.add(org)
        await session.flush()

        with acting_as(org.id):
            owner = User(
                org_id=org.id,
                email=owner_email.strip().lower(),
                full_name=name + " Owner",
                password_hash=hash_password(owner_password),
                role=UserRole.OWNER,
            )
            session.add(owner)
            await session.flush()
        return org, owner
