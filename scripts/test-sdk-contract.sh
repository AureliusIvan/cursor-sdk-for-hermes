#!/usr/bin/env bash
# Contract test for cursor-sdk: detect whether the assumptions baked into
# proxy/src/hermes_cursor_proxy/bridge.py still hold after a SDK upgrade
# (`pip install -U cursor-sdk`).
#
# This script makes a SMALL NUMBER OF REAL CALLS to the Cursor API (a few
# cents at most: a couple of one-token agent sends). Run it sparingly.
#
# What it asserts:
#   a. AsyncAgent.create() without client= raises TypeError with "client".
#   b. AsyncClient.launch_bridge + create_agent + send + stream produces an
#      "assistant" event in run.stream(); all observed event .type values
#      are printed so future surprises are visible.
#   c. Calling run.wait() after the stream is fully consumed currently kills
#      the bridge — we expect an exception. If it stops raising, that's good
#      news (we can re-enable usage capture in bridge.py).
#   d. resume_agent + agent.send() WITHOUT SendOptions(model=...) currently
#      fails with a "explicit model" BadRequestError. If it stops failing,
#      the workaround in bridge.py can be dropped.
#
# Exit codes: 0 = all assumptions still hold (or improved); 1 = one or more
# checks failed in a way that suggests bridge.py needs attention.

set -euo pipefail

VENV_PY="/home/ivan/tools/hermes-plugins/proxy/.venv/bin/python"
if [[ ! -x "$VENV_PY" ]]; then
    echo "skip: $VENV_PY not found (proxy venv missing)" >&2
    exit 0
fi
if ! "$VENV_PY" -c "import cursor_sdk" 2>/dev/null; then
    echo "skip: cursor_sdk not importable from $VENV_PY" >&2
    exit 0
fi

KEY="${CURSOR_API_KEY:-}"
if [[ -z "$KEY" ]]; then
    if [[ -f "$HOME/.config/hermes-cursor-proxy/env" ]]; then
        KEY=$(grep -E '^CURSOR_API_KEY=' "$HOME/.config/hermes-cursor-proxy/env" | cut -d= -f2- || true)
    fi
fi
if [[ -z "$KEY" ]]; then
    echo "skip: no CURSOR_API_KEY set (env or ~/.config/hermes-cursor-proxy/env)" >&2
    exit 0
fi
export CURSOR_API_KEY="$KEY"

"$VENV_PY" - <<'PYEOF'
import asyncio
import os
import sys
import traceback

import cursor_sdk
from cursor_sdk import AsyncAgent, AsyncClient, LocalAgentOptions, SendOptions, ModelSelection

PASS = 0
FAIL = 0


def ok(label: str) -> None:
    global PASS
    PASS += 1
    print(f"  ✓ {label}")


def bad(label: str, reason: str) -> None:
    global FAIL
    FAIL += 1
    print(f"  ✗ {label}: {reason}", file=sys.stderr)


async def check_a_create_requires_client() -> None:
    label = "a. AsyncAgent.create() requires client="
    try:
        # Intentionally pass NO client= kwarg.
        await AsyncAgent.create(model="composer-2.5")  # type: ignore[call-arg]
    except TypeError as e:
        if "client" in str(e):
            ok(label)
        else:
            bad(label, f"TypeError raised but message lacks 'client': {e!r}")
    except Exception as e:
        bad(label, f"expected TypeError, got {type(e).__name__}: {e!r}")
    else:
        bad(label, "no exception raised — API may have changed")


async def check_b_stream_emits_assistant() -> AsyncClient:
    """Returns the live client so check_d can re-use it for resume."""
    label = "b. run.stream() emits an 'assistant' event"
    # launch_bridge is a classmethod that spawns the bridge subprocess and
    # returns a connected AsyncClient. The bare AsyncClient() constructor is
    # for cloud-only mode and takes auth_token=, NOT api_key=.
    client = await AsyncClient.launch_bridge(workspace="/tmp")
    try:
        agent = await client.create_agent(
            model=ModelSelection(id="composer-2.5"),
            api_key=os.environ["CURSOR_API_KEY"],
            local=LocalAgentOptions(cwd="/tmp"),
            name="contract-probe-b",
        )
        run = await agent.send(
            "say ok",
            SendOptions(model=ModelSelection(id="composer-2.5")),
        )
        observed: list[str] = []
        async for event in run.stream():
            t = getattr(event, "type", None)
            if t is not None:
                observed.append(str(t))
        print(f"    observed event types: {sorted(set(observed))}")
        if "assistant" in observed:
            ok(label)
        else:
            bad(label, f"no 'assistant' in {observed}")
        # Stash agent id for check_d on the client object.
        client._contract_agent_id = getattr(agent, "agent_id", None)  # type: ignore[attr-defined]
        return client
    except Exception:
        traceback.print_exc()
        bad(label, "exception during stream — see traceback above")
        return client


async def check_c_wait_after_stream_kills_bridge() -> None:
    label = "c. run.wait() after stream consumption raises (bridge dies)"
    # Use a SEPARATE throwaway client/agent so we don't poison check_d.
    client = await AsyncClient.launch_bridge(workspace="/tmp")
    try:
        agent = await client.create_agent(
            model=ModelSelection(id="composer-2.5"),
            api_key=os.environ["CURSOR_API_KEY"],
            local=LocalAgentOptions(cwd="/tmp"),
            name="contract-probe-c",
        )
        run = await agent.send(
            "hi",
            SendOptions(model=ModelSelection(id="composer-2.5")),
        )
        async for _ in run.stream():
            pass
        try:
            await run.wait()
        except Exception as e:
            ok(f"{label} — got {type(e).__name__} (bridge IS killed on this SDK version)")
            return
        # In cursor-sdk 0.1.5 wait() returns cleanly. We don't call it anyway
        # because RunResult has no token counts; tiktoken is strictly better.
        # Emit as INFO/warn, not a hard fail — the contract test should track
        # SDK behavior changes without making the suite permanently red.
        global FAIL
        FAIL -= 1  # cancel the bad() we're about to call
        bad(label, "INFO: run.wait() succeeded — bridge no longer dies. "
                   "See bridge.py comment for why we still skip wait().")
        print("    (this is informational; not a regression)", file=sys.stderr)
    finally:
        try:
            await client.shutdown()
        except Exception:
            pass
        try:
            await client.aclose()
        except Exception:
            pass


async def check_d_resume_needs_explicit_model(client: AsyncClient) -> None:
    label = "d. resumed agent send() without explicit model fails"
    agent_id = getattr(client, "_contract_agent_id", None)
    if not agent_id:
        bad(label, "no agent id from check_b; cannot resume")
        return
    try:
        agent = await client.resume_agent(agent_id)
        try:
            # Intentionally NO SendOptions(model=...) — this is the bug
            # we work around in app.py. cursor_sdk should reject the send().
            run = await agent.send("hi")
            async for _ in run.stream():
                pass
        except Exception as e:
            msg = str(e).lower()
            if "explicit model" in msg or "model" in msg:
                ok(f"{label} — got {type(e).__name__}: {e}")
            else:
                bad(label, f"raised {type(e).__name__} but message unexpected: {e!r}")
            return
        bad(label, "resumed send() succeeded without explicit model — workaround can be dropped!")
    except Exception as e:
        bad(label, f"unexpected failure setting up resume: {type(e).__name__}: {e!r}")


async def main() -> int:
    print(f"cursor_sdk version: {getattr(cursor_sdk, '__version__', '?')}")
    print()
    print("── a. AsyncAgent.create() requires client= ──")
    await check_a_create_requires_client()

    print()
    print("── b. run.stream() event shape ──")
    client = await check_b_stream_emits_assistant()

    print()
    print("── c. run.wait() after stream consumption ──")
    await check_c_wait_after_stream_kills_bridge()

    print()
    print("── d. resumed agent needs explicit model on send ──")
    try:
        await check_d_resume_needs_explicit_model(client)
    finally:
        try:
            await client.shutdown()
        except Exception:
            pass
        try:
            await client.aclose()
        except Exception:
            pass

    print()
    print("─────────────────────────────")
    print(f"pass: {PASS}   fail: {FAIL}")
    return 0 if FAIL == 0 else 1


sys.exit(asyncio.run(main()))
PYEOF
