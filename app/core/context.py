"""Request-scoped context.

Tenancy and identity are carried in context variables rather than threaded
through every call signature. The ORM layer reads ``current_org_id`` to scope
every query, so a handler that forgets a ``WHERE org_id = ...`` clause still
cannot read another tenant's rows.
"""

from __future__ import annotations

import uuid
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
_org_id: ContextVar[uuid.UUID | None] = ContextVar("org_id", default=None)
_user_id: ContextVar[uuid.UUID | None] = ContextVar("user_id", default=None)
_bypass_tenant_scope: ContextVar[bool] = ContextVar("bypass_tenant_scope", default=False)


@dataclass(slots=True)
class _Tokens:
    request: Token | None = None
    org: Token | None = None
    user: Token | None = None


def current_request_id() -> str | None:
    return _request_id.get()


def current_org_id() -> uuid.UUID | None:
    return _org_id.get()


def current_user_id() -> uuid.UUID | None:
    return _user_id.get()


def tenant_scope_bypassed() -> bool:
    return _bypass_tenant_scope.get()


def set_request_id(value: str) -> Token:
    return _request_id.set(value)


def set_principal(org_id: uuid.UUID | None, user_id: uuid.UUID | None = None) -> _Tokens:
    """Bind the acting tenant and user for the remainder of this context."""
    return _Tokens(org=_org_id.set(org_id), user=_user_id.set(user_id))


def reset_principal(tokens: _Tokens) -> None:
    if tokens.org is not None:
        _org_id.reset(tokens.org)
    if tokens.user is not None:
        _user_id.reset(tokens.user)


@contextmanager
def acting_as(org_id: uuid.UUID | None, user_id: uuid.UUID | None = None):
    """Temporarily act as a tenant — used by background workers and tests."""
    tokens = set_principal(org_id, user_id)
    try:
        yield
    finally:
        reset_principal(tokens)


@contextmanager
def unscoped():
    """Disable automatic tenant filtering.

    Only for genuinely cross-tenant work: migrations, platform admin reporting
    and the worker loop that picks jobs off the shared queue. Every use should
    be obvious in review, which is why it is a context manager and not a flag.
    """
    token = _bypass_tenant_scope.set(True)
    try:
        yield
    finally:
        _bypass_tenant_scope.reset(token)
