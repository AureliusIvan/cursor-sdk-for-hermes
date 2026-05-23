"""Cursor Composer provider for Hermes.

Talks to a local proxy (see ../../proxy) that exposes an OpenAI-compatible
/v1/chat/completions endpoint and drives `cursor-sdk` on the inside.

Hermes won't reach Composer directly because Cursor doesn't expose a public
inference endpoint — the proxy is the bridge.
"""

from __future__ import annotations

import os

from providers import register_provider
from providers.base import ProviderProfile

# Override with HERMES_CURSOR_PROXY_URL if the proxy is bound elsewhere.
_PROXY_BASE = os.environ.get(
    "HERMES_CURSOR_PROXY_URL", "http://127.0.0.1:8765/v1"
).rstrip("/")


cursor_composer = ProviderProfile(
    name="cursor",
    aliases=("cursor-composer", "composer"),
    api_mode="chat_completions",
    display_name="Cursor Composer",
    description="Cursor Composer (via local cursor-sdk proxy)",
    signup_url="https://cursor.com/",
    env_vars=("CURSOR_API_KEY",),
    base_url=_PROXY_BASE,
    auth_type="api_key",
    # Proxy serves /v1/models too, but the live catalog only reflects what the
    # proxy is configured to expose. Keep a static fallback for the picker.
    fallback_models=(
        "composer-2.5",
        "composer-fast",
    ),
    default_aux_model="composer-fast",
    # Composer doesn't accept the typical OpenAI temperature/top-p knobs — the
    # proxy will drop them, but mark this so Hermes doesn't try to drive them.
    fixed_temperature=None,
    supports_health_check=True,
)

register_provider(cursor_composer)
