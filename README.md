# cursor-sdk-for-hermes

Use **Cursor Composer** as a model provider inside [Hermes](https://hermes-agent.nousresearch.com/).

Hermes can only talk to providers that expose an OpenAI-style HTTP endpoint, and
Cursor has no such public endpoint — Composer is only reachable through the
`cursor-sdk` agent runtime. This repo bridges the gap: a small local proxy makes
Composer *look like* an OpenAI `chat/completions` server, and a declarative Hermes
plugin points at it. The result is `composer-2.5` / `composer-fast` selectable as a
normal provider in the Hermes chat surface.

```
┌──────────┐   POST /v1/chat/completions   ┌──────────────────────┐   gRPC over    ┌─────────────────┐
│  Hermes  │ ────────────────────────────▶ │  hermes-cursor-proxy │ ── HTTP/2 ───▶ │  cursor bridge  │
│  (agent) │   (OpenAI-compatible, SSE)     │  FastAPI + cursor-sdk │   (subprocess) │  = Composer     │
└──────────┘ ◀──────────────────────────── └──────────────────────┘ ◀───────────── └─────────────────┘
      ▲  cursor-composer plugin                127.0.0.1:8765                          your workspace
      │  (ProviderProfile, declarative)                                                (read/write)
```

> **Single-user, loopback-only.** The proxy binds `127.0.0.1` and is **not** a
> multi-tenant service. See [Security model](#security-model) before changing the bind.

---

## What's in here

| Path | What it is |
|---|---|
| `model-providers/cursor-composer/` | The Hermes `ProviderProfile` — declarative auth + URL + request quirks. Symlinked into `~/.hermes/plugins/`. |
| `proxy/` | The local proxy (FastAPI + `cursor-sdk`). Exposes `POST /v1/chat/completions`, `/v1/models`, `/health`, `/metrics` on `127.0.0.1:8765`. |
| `scripts/install-symlink.sh` | Symlinks the plugin + systemd unit into place and scaffolds a `0600` env file. Idempotent. |
| `scripts/test-roundtrip.sh` | HTTP integration test against the running proxy (models, streaming, blocking, error envelope, `reasoning_effort`, workspace rejection). |
| `scripts/test-sdk-contract.sh` | Asserts the `cursor-sdk` behaviours the proxy depends on. Run after bumping the SDK pin. |
| `systemd/hermes-cursor-proxy.service` | `--user` unit that keeps the proxy running on login. |
| `.claude/skills/` | Claude Code skills capturing the install playbook (`setup`) and the hard-won `cursor-sdk` gotchas. |

## Why a proxy and not an in-process plugin

Hermes' `ProviderProfile` is purely declarative — auth, URL, and request quirks. The
transport (HTTP) lives in `AIAgent`, and the four supported `api_mode`s
(`chat_completions`, `codex_responses`, `anthropic_messages`, `bedrock_converse`) all
expect a real endpoint to call. There is no plugin hook for inline inference, and
Cursor exposes no public chat-completions endpoint. So we bridge: the plugin claims
Composer speaks chat-completions, and a tiny local service makes that true by calling
`cursor-sdk` on the other side.

## Requirements

- **Python ≥ 3.10**
- **Hermes CLI** installed and on `PATH`
- A **Cursor API key** (`CURSOR_API_KEY`) — get one at <https://cursor.com/>
- Linux with `systemd --user` (the managed-service path; you can also run the proxy by hand)

## Setup

```bash
# 1. Install the proxy into its own venv
cd proxy
python3 -m venv .venv && .venv/bin/pip install -e .

# 2. Symlink the plugin + systemd unit into Hermes' user dirs (idempotent)
../scripts/install-symlink.sh

# 3. Set your key + workspace in the scaffolded env file
#    ~/.config/hermes-cursor-proxy/env  →  CURSOR_API_KEY=...  HERMES_CURSOR_PROXY_CWD=...
$EDITOR ~/.config/hermes-cursor-proxy/env

# 4. Start the proxy as a managed service
systemctl --user enable --now hermes-cursor-proxy.service

# 5. Use the provider from Hermes
hermes chat -q "Reply with one word: PONG" --provider cursor --model composer-2.5
```

Verify end-to-end any time with:

```bash
curl -s http://127.0.0.1:8765/health        # {"status":"ok",...}
scripts/test-roundtrip.sh                    # full HTTP integration test
```

> If this repo was moved or renamed, two things break: the venv shebangs (rebuild
> `.venv`) and the systemd unit's hardcoded `ExecStart` path (add a drop-in override).
> The bundled `setup` skill walks both. Run it from Claude Code with `/setup`.

## Configuration

All configuration lives in `~/.config/hermes-cursor-proxy/env` (read by the systemd unit):

| Variable | Default | Purpose |
|---|---|---|
| `CURSOR_API_KEY` | *(required)* | Passed through to `cursor-sdk`. Never logged. |
| `HERMES_CURSOR_PROXY_CWD` | `~/Project` or a locked-down fallback | The workspace Composer may read/write. Keep it tight. |
| `HERMES_CURSOR_PROXY_WORKSPACE_ALLOWLIST` | *(unset)* | Extra roots the per-request `x-workspace` header may resolve under. |
| `HERMES_CURSOR_PROXY_SHOW_TOOL_NARRATION` | `0` | Set `1` to surface Composer's internal tool activity as inline `[edit] src/foo.ts` annotations. |

## Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible completions (streaming SSE + blocking). |
| `GET /v1/models` | Lists `composer-2.5` / `composer-fast`. |
| `GET /health` | Liveness + bridge status. |
| `GET /metrics` | Observability counters — bridge relaunches, stream deaths, invisible replay recoveries, in-flight requests. |

## Security model

This proxy is designed for **a single user on their own laptop**, bound to loopback
(`127.0.0.1`) only. It is **not** a multi-tenant service: there is no per-caller
authentication beyond the shared `CURSOR_API_KEY`, and any process on the machine that
can reach `127.0.0.1:8765` can issue requests under that key. **Don't expose the port
to a LAN.**

Composer needs a filesystem workspace to operate on. The proxy enforces an allowlist
via `HERMES_CURSOR_PROXY_CWD` (and optionally `HERMES_CURSOR_PROXY_WORKSPACE_ALLOWLIST`);
the per-request `x-workspace` header is rejected with `400` unless its resolved real
path sits under one of those roots. The default scaffold picks a narrow directory so a
stray header can't walk the whole home dir.

**TOCTOU on workspace paths is explicitly out of scope** — between the allowlist check
and Composer actually opening files, a symlink could be swapped. Defending against that
would require `O_PATH` fd handling end-to-end and is overkill for a single-user dev box.
If you ever multi-tenant this, fix that first.

## Architecture caveat: Composer is itself an agent

Composer runs its own tools internally (edit, run, read) and returns one finished
response per turn. When Hermes selects this provider, **Hermes' own tool ecosystem sits
out** — the proxy can surface Composer's tool activity as inline text annotations (off
by default) so you can see what happened, but Hermes' agent loop is not driving them.

Practical consequences:

- Host tool ecosystems (Hermes' `Edit`/`Bash`/MCP/skills) don't run — Composer ran its own.
- Host UIs that split bubbles per agent-loop turn get **one bubble per Composer reply**.
- Mid-session system-prompt changes don't propagate; the proxy flags this with an
  `X-Hermes-System-Mutated: ignored` response header.

Use this provider when you want **Composer-as-the-agent** inside the Hermes chat
surface. For **Hermes-as-the-agent**, use a normal chat-completions provider with tool use.

## Reliability

The `cursor-sdk` local bridge is a subprocess that can die silently under load. The
proxy defends with a four-layer strategy — background keepalive ping, per-request
relaunch-and-retry on both create and send, and an **invisible cold-start replay** that
recovers a stream that died before any content reached the client (the user sees only a
few seconds of extra latency, never an error). The `/metrics` counters
(`bridge_relaunches_total`, `stream_died_total`, `replay_recoveries_total`) distinguish
visible failures from masked ones. The gory details and the two distinct bridge-death
failure modes are documented in the `cursor-sdk` skill under `.claude/skills/`.

## Upgrading cursor-sdk

`proxy/pyproject.toml` pins `cursor-sdk==0.1.5` exactly — the pre-1.0 API still moves
and every workaround in this repo could break on a non-patch bump. To upgrade: bump the
pin, reinstall, then run `scripts/test-sdk-contract.sh` (a few cents in real API calls)
and `scripts/test-roundtrip.sh`. See the `cursor-sdk` skill for the full workflow.

## License

MIT — see [LICENSE](LICENSE).
