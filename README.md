# hermes-plugins

User plugins for [Hermes](https://hermes-agent.nousresearch.com/).

## What's in here

- `model-providers/cursor-composer/` — Hermes `ProviderProfile` that points at a
  local proxy emulating Cursor Composer as an OpenAI-compatible endpoint.
- `proxy/` — the local proxy (FastAPI + `cursor-sdk`) the plugin talks to.
  Exposes `POST /v1/chat/completions` on `127.0.0.1:8765`, drives Composer
  under the hood.
- `scripts/install-symlink.sh` — symlinks the plugin into
  `~/.hermes/plugins/model-providers/`.
- `systemd/hermes-cursor-proxy.service` — `--user` unit to keep the proxy
  running on login.

## Why a proxy and not an in-process plugin

Hermes' `ProviderProfile` is purely declarative — auth + URL + request quirks.
The transport (HTTP) lives in `AIAgent`, and the four supported `api_mode`s
(`chat_completions`, `codex_responses`, `anthropic_messages`, `bedrock_converse`)
all expect a real endpoint to call. There is no plugin hook to do inline
inference, and Cursor exposes no public chat-completions endpoint. So we
bridge: the plugin claims Composer speaks chat-completions, and a tiny local
service makes that true by calling `cursor-sdk` on the other side.

## Setup

```bash
# 1. Install proxy deps
cd proxy
python3 -m venv .venv && .venv/bin/pip install -e .

# 2. Symlink the plugin into Hermes' user plugin dir
../scripts/install-symlink.sh

# 3. Start the proxy
systemctl --user enable --now hermes-cursor-proxy.service

# 4. Pick the provider in Hermes
hermes chat -q "hello" --provider cursor --model composer-2.5
```

Requires `CURSOR_API_KEY` exported (the proxy passes it through to `cursor-sdk`).

## Threat model

This proxy is designed for **a single user on their own laptop**, bound to
loopback (`127.0.0.1`) only. It is **not** a multi-tenant service: there is no
per-caller authentication beyond a shared `CURSOR_API_KEY`, and any process on
the machine that can reach `127.0.0.1:8765` can issue requests under that key.
Don't expose the port to a LAN.

Composer needs a filesystem workspace to operate on. The proxy enforces an
allowlist via `HERMES_CURSOR_PROXY_CWD` (and optionally
`HERMES_CURSOR_PROXY_WORKSPACE_ALLOWLIST`); the per-request `x-workspace`
header is rejected with 400 unless its resolved real path sits under one of
those roots. The default scaffold picks a narrow directory (`~/Project` if
present, else `~/tmp/cursor-workspace`) so a stray header can't walk the whole
home dir. **TOCTOU on workspace paths is explicitly out of scope** — between
the allowlist check and Composer actually opening files, a symlink could be
swapped. Defending against that would require O_PATH fd handling end-to-end
and is overkill for a single-user dev box; if you ever multi-tenant this, fix
that first.

## Architecture caveat

Composer runs its own tools internally (edit, run, read). When Hermes selects
this provider, **Hermes' own tool ecosystem sits out** — the proxy surfaces
Composer's tool activity as inline text annotations (`[edit] src/foo.ts`) so you
can see what happened, but Hermes' agent loop is not driving them. Use this
provider when you want Composer-as-the-agent inside the Hermes chat surface.
For Hermes-as-the-agent, use a normal chat-completions provider with tool use.
