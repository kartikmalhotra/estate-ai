"""Tenancy and identity: organisations, their users, API keys and audit trail."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import Boolean, DateTime, ForeignKey, Index, String, Text, UniqueConstraint, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TenantScoped, TimestampMixin, UUIDPrimaryKeyMixin
from app.db.types import JSONColumn, StringEnum
from app.models.enums import OrgStatus, UserRole

if TYPE_CHECKING:
    from app.models.property import Property


class Organization(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """A tenant. Every other table in the system hangs off this row."""

    __tablename__ = "organizations"
    __table_args__ = (Index("ix_organizations_status", "status"),)

    name: Mapped[str] = mapped_column(String(200), nullable=False)
    slug: Mapped[str] = mapped_column(String(80), nullable=False, unique=True, index=True)
    status: Mapped[OrgStatus] = mapped_column(
        StringEnum(OrgStatus), default=OrgStatus.TRIAL, nullable=False
    )

    primary_city: Mapped[str | None] = mapped_column(String(120))
    contact_email: Mapped[str | None] = mapped_column(String(320))
    contact_phone: Mapped[str | None] = mapped_column(String(32))
    timezone: Mapped[str] = mapped_column(String(64), default="Asia/Kolkata", nullable=False)
    currency: Mapped[str] = mapped_column(String(3), default="INR", nullable=False)

    # Per-tenant behaviour: assistant tone, business hours, qualification
    # thresholds, enabled channels. Kept as a document because tenants add
    # knobs faster than we want to add columns.
    settings: Mapped[dict[str, Any]] = mapped_column(
        JSONColumn(), default=dict, nullable=False
    )

    users: Mapped[list[User]] = relationship(
        back_populates="organization", cascade="all, delete-orphan", lazy="selectin"
    )
    properties: Mapped[list[Property]] = relationship(
        back_populates="organization", cascade="all, delete-orphan"
    )

    @property
    def is_active(self) -> bool:
        return self.status in {OrgStatus.TRIAL, OrgStatus.ACTIVE}


class User(Base, UUIDPrimaryKeyMixin, TimestampMixin, TenantScoped):
    """A person who works for the brokerage: agent, manager, admin or owner."""

    __tablename__ = "users"
    __extra_table_args__ = (
        UniqueConstraint("org_id", "email", name="uq_users_org_id_email"),
    )

    email: Mapped[str] = mapped_column(String(320), nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    full_name: Mapped[str] = mapped_column(String(200), nullable=False)
    phone: Mapped[str | None] = mapped_column(String(32))
    role: Mapped[UserRole] = mapped_column(
        StringEnum(UserRole), default=UserRole.AGENT, nullable=False
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    last_login_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))

    # Bumped on password change or forced logout; access tokens issued before
    # this instant are rejected even though they have not expired.
    tokens_valid_from: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))

    organization: Mapped[Organization] = relationship(back_populates="users")

    def __repr__(self) -> str:
        return f"<User {self.email} role={self.role}>"


class ApiKey(Base, UUIDPrimaryKeyMixin, TimestampMixin, TenantScoped):
    """Server-to-server credential, and the identity behind the public chat widget."""

    __tablename__ = "api_keys"
    __extra_table_args__ = (Index("ix_api_keys_prefix", "prefix"),)

    name: Mapped[str] = mapped_column(String(120), nullable=False)
    prefix: Mapped[str] = mapped_column(String(32), nullable=False)
    key_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    scopes: Mapped[list[str]] = mapped_column(JSONColumn(), default=list, nullable=False)
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    last_used_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))

    @property
    def is_usable(self) -> bool:
        if self.revoked_at is not None:
            return False
        if self.expires_at is None:
            return True
        return self.expires_at > dt.datetime.now(dt.UTC)


class AuditLog(Base, UUIDPrimaryKeyMixin, TimestampMixin, TenantScoped):
    """Append-only record of consequential actions.

    Written for anything that changes money, ownership, consent or access —
    the things a brokerage will eventually be asked to account for.
    """

    __tablename__ = "audit_logs"
    __extra_table_args__ = (
        Index("ix_audit_logs_entity", "entity_type", "entity_id"),
        Index("ix_audit_logs_action", "action"),
    )

    actor_user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    actor_label: Mapped[str] = mapped_column(String(120), default="system", nullable=False)
    action: Mapped[str] = mapped_column(String(80), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(80), nullable=False)
    entity_id: Mapped[str | None] = mapped_column(String(64))
    request_id: Mapped[str | None] = mapped_column(String(64))
    ip_address: Mapped[str | None] = mapped_column(String(64))
    changes: Mapped[dict[str, Any]] = mapped_column(JSONColumn(), default=dict, nullable=False)
