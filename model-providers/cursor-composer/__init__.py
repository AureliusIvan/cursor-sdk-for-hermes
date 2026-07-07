"""Cursor Composer provider for Hermes.

Talks to a local proxy (see ../../proxy) that exposes an OpenAI-compatible
/v1/chat/completions endpoint and drives `cursor-sdk` on the inside.

Hermes won't reach Composer directly because Cursor doesn't expose a public
inference endpoint — the proxy is the bridge.
"""

from __future__ import annotations

import os

from providers import register_provider
from providers.base import OMIT_TEMPERATURE, ProviderProfile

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
    fallback_models=(
        "default",
        "composer-2.5",
        "claude-opus-4-8",
        "gpt-5.5",
        "claude-fable-5",
        "claude-sonnet-5",
        "claude-sonnet-4-6",
        "composer-2",
        "gpt-5.3-codex",
        "claude-opus-4-7",
        "grok-build-0.1",
        "gpt-5.4",
        "claude-opus-4-6",
        "claude-opus-4-5",
        "gpt-5.2",
        "gemini-3.1-pro",
        "gpt-5.4-mini",
        "gpt-5.4-nano",
        "claude-haiku-4-5",
        "grok-4.3",
        "claude-sonnet-4-5",
        "gpt-5.2-codex",
        "gpt-5.1-codex-max",
        "gpt-5.1",
        "gemini-3-flash",
        "gemini-3.5-flash",
        "gpt-5.1-codex-mini",
        "claude-sonnet-4",
        "gpt-5-mini",
        "gemini-2.5-flash",
        "kimi-k2.7-code",
        "glm-5.2",
    ),
    # Aux model is what Hermes uses for cheap auxiliary tasks (summarization,
    # memory flushes, vision). Composer is a coding-tuned model at coding-tier
    # pricing — wrong fit for aux. Empty string is the correct sentinel here:
    # Hermes' agent/auxiliary_client.py:_get_aux_model_for_provider does a
    # truthy check ``if _p and _p.default_aux_model:`` and falls through to its
    # _API_KEY_PROVIDER_AUX_MODELS_FALLBACK dict (no "cursor" entry → empty)
    # when this is falsy. That means Hermes will use *its* configured global
    # aux model (or skip aux features) rather than billing them to Composer.
    default_aux_model="",
    # Composer manages its own sampling — omit temperature entirely rather
    # than letting Hermes pass a default. (None on this field means "use
    # caller default"; OMIT_TEMPERATURE actually suppresses.)
    fixed_temperature=OMIT_TEMPERATURE,
    supports_health_check=True,
)

register_provider(cursor_composer)
