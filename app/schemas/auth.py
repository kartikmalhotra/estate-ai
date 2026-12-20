"""Authentication payloads."""

from __future__ import annotations

import datetime as dt
import uuid

from pydantic import BaseModel, EmailStr, Field

from app.models.enums import UserRole
from app.schemas.common import Schema


class LoginRequest(BaseModel):
    org_slug: str = Field(
        min_length=1,
        max_length=80,
        description="The organisation's slug; staff accounts are scoped to one tenant.",
    )
    email: EmailStr
    password: str = Field(min_length=1, max_length=200)


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int = Field(description="Access token lifetime in seconds.")


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=1)


class UserOut(Schema):
    id: uuid.UUID
    email: str
    full_name: str
    role: UserRole
    phone: str | None = None
    is_active: bool
    last_login_at: dt.datetime | None = None


class OrganizationOut(Schema):
    id: uuid.UUID
    name: str
    slug: str
    primary_city: str | None = None
    timezone: str
    currency: str


class WhoAmI(BaseModel):
    organization: OrganizationOut
    user: UserOut | None = None
    # Present when authenticated by API key rather than a user session.
    api_key_prefix: str | None = None
    scopes: list[str] = Field(default_factory=list)


class CreateUserRequest(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=1, max_length=200)
    password: str = Field(
        min_length=12,
        max_length=200,
        description="At least 12 characters; stored as an Argon2 hash.",
    )
    role: UserRole = UserRole.AGENT
    phone: str | None = Field(default=None, max_length=32)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=200)
    new_password: str = Field(min_length=12, max_length=200)


class ApiKeyCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    scopes: list[str] = Field(
        default_factory=lambda: ["chat:write", "properties:read"],
        description="Capabilities this key grants, e.g. chat:write, properties:read.",
    )
    expires_in_days: int | None = Field(default=None, ge=1, le=3650)


class ApiKeyOut(Schema):
    id: uuid.UUID
    name: str
    prefix: str
    scopes: list[str]
    created_at: dt.datetime
    last_used_at: dt.datetime | None = None
    expires_at: dt.datetime | None = None
    revoked_at: dt.datetime | None = None


class ApiKeyCreated(BaseModel):
    api_key: ApiKeyOut
    secret: str = Field(description="The full key. Shown once and never stored.")
