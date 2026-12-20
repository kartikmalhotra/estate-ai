"""Selecting and configuring a tenant's channel adapter.

Credentials live in ``Organization.settings`` under ``channels`` rather than
in environment variables, because each brokerage brings its own WhatsApp
number and Twilio account. A platform-wide env var cannot express that.
"""

from __future__ import annotations

from typing import Any

from app.channels.base import ChannelAdapter, ChannelConfigurationError
from app.channels.twilio import TwilioAdapter
from app.channels.whatsapp import WhatsAppAdapter
from app.models import Organization

ADAPTERS: dict[str, type[ChannelAdapter]] = {
    WhatsAppAdapter.name: WhatsAppAdapter,
    TwilioAdapter.name: TwilioAdapter,
}


def channel_settings(organization: Organization, provider: str) -> dict[str, Any]:
    channels = (organization.settings or {}).get("channels") or {}
    config = channels.get(provider)
    if not isinstance(config, dict):
        raise ChannelConfigurationError(
            f"'{provider}' is not configured for {organization.slug}."
        )
    return config


def get_adapter(provider: str, organization: Organization) -> ChannelAdapter:
    adapter_class = ADAPTERS.get(provider)
    if adapter_class is None:
        raise ChannelConfigurationError(f"Unknown channel provider '{provider}'.")

    if adapter_class is TwilioAdapter:
        config = channel_settings(organization, provider)
        return TwilioAdapter(public_url=config.get("public_url"))
    return adapter_class()


def webhook_secret(organization: Organization, provider: str) -> str:
    """The secret this provider's signatures are verified against."""
    config = channel_settings(organization, provider)
    secret = config.get("app_secret") or config.get("auth_token") or ""
    if not secret:
        raise ChannelConfigurationError(
            f"'{provider}' has no signing secret configured for {organization.slug}."
        )
    return str(secret)


def verify_token(organization: Organization, provider: str) -> str:
    """The token used for a provider's subscription handshake."""
    return str(channel_settings(organization, provider).get("verify_token") or "")


def send_credentials(organization: Organization, provider: str) -> dict[str, Any]:
    return channel_settings(organization, provider)


def configured_providers(organization: Organization) -> list[str]:
    channels = (organization.settings or {}).get("channels") or {}
    return sorted(name for name in channels if name in ADAPTERS)
