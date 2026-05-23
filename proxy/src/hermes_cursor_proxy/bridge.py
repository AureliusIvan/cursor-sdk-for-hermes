"""Translate between Cursor SDK message stream and OpenAI chat-completions.

Two directions:

1. OpenAI request → Cursor input: rendering Hermes' messages list into either
   a single bootstrap prompt (cold start) or a tail-only user message (resume).
2. Cursor stream events → OpenAI SSE delta chunks, with periodic keepalive
   comments so long Composer think-time doesn't trigger client idle timeouts.

Composer's *internal* tool activity is surfaced as inline text annotations
(``[edit src/foo.ts]``) so the user sees what happened, without Hermes' agent
loop trying to execute them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

log = logging.getLogger("hermes-cursor-proxy.bridge")

# Comment-ping cadence: SSE comments start with `:` and are dropped by every
# compliant client, but they reset httpx/curl/nginx idle timers. 15s is well
# inside the typical 60s default httpx read timeout.
_KEEPALIVE_INTERVAL_S = 15.0


# ---- request rendering ----------------------------------------------------


def render_initial_prompt(messages: list[dict[str, Any]]) -> str:
    """Render the full conversation as a single prompt for a fresh agent.

    Used when we don't have a cached agent_id for this conversation. Keeps
    system messages at the top, then a transcript, then the current ask, so
    Composer sees the same context Hermes thinks it sent.
    """
    systems: list[str] = []
    history: list[str] = []
    current = ""

    for i, m in enumerate(messages):
        role = (m.get("role") or "").lower()
        content = _flatten_content(m.get("content"))
        if not content:
            continue
        is_last = i == len(messages) - 1
        if role == "system":
            systems.append(content)
        elif role == "user" and is_last:
            current = content
        elif role in ("user", "assistant", "tool"):
            label = {"user": "USER", "assistant": "ASSISTANT", "tool": "TOOL"}[role]
            history.append(f"{label}: {content}")

    parts: list[str] = []
    if systems:
        parts.append("\n\n".join(systems).strip())
    if history:
        parts.append("# Prior conversation\n\n" + "\n\n".join(history))
    if current:
        parts.append("# Current request\n\n" + current)
    return "\n\n".join(parts).strip()


def latest_user_text(messages: list[dict[str, Any]]) -> str:
    """Return the text of the final user message (for resume turns)."""
    for m in reversed(messages):
        if (m.get("role") or "").lower() == "user":
            return _flatten_content(m.get("content"))
    return ""


def _flatten_content(content: Any) -> str:
    """OpenAI content: string OR list of {type:"text"|...}. Normalize to str."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                out.append(part.get("text", ""))
            elif isinstance(part, str):
                out.append(part)
            # image_url / tool_use parts intentionally skipped — cursor-sdk
            # has its own image path (SDKImage); not bridged yet.
        return "\n".join(p for p in out if p)
    return str(content)


# ---- streaming state ------------------------------------------------------


@dataclass
class StreamState:
    completion_id: str
    model: str
    created: int
    include_usage: bool = False
    saw_any_text: bool = False
    turn_ended_cleanly: bool = False
    finish_reason: str = "stop"
    usage: dict[str, Any] | None = None
    unknown_event_types: set[str] = field(default_factory=set)


def new_completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def _chunk_payload(state: StreamState, *, delta: dict[str, Any] | None = None,
                   finish_reason: str | None = None) -> dict[str, Any]:
    return {
        "id": state.completion_id,
        "object": "chat.completion.chunk",
        "created": state.created,
        "model": state.model,
        "choices": [
            {
                "index": 0,
                "delta": delta or {},
                "finish_reason": finish_reason,
            }
        ],
    }


def sse_chunk(state: StreamState, *, delta: dict[str, Any] | None = None,
              finish_reason: str | None = None) -> str:
    return f"data: {json.dumps(_chunk_payload(state, delta=delta, finish_reason=finish_reason), ensure_ascii=False)}\n\n"


def sse_done() -> str:
    return "data: [DONE]\n\n"


def sse_keepalive() -> str:
    # SSE comment line; ignored by clients but resets idle timers.
    return ": keepalive\n\n"


# ---- cursor event → openai delta -----------------------------------------

_INTERESTING_TOOL_FIELDS = ("path", "file", "filename", "command", "cmd", "url", "query")


def format_tool_started(tool_call: Any) -> str:
    if not isinstance(tool_call, dict):
        return ""
    name = tool_call.get("name") or "tool"
    args = tool_call.get("args") or tool_call.get("input") or {}
    hint = _arg_hint(args)
    return f"\n\n`[{name}{(' ' + hint) if hint else ''}]`\n"


def format_tool_completed(tool_call: Any, status: str | None) -> str:
    if status and status not in ("completed", "success", "ok"):
        return f" ↳ _{status}_\n"
    return ""


def _arg_hint(args: Any) -> str:
    if not isinstance(args, dict):
        return ""
    for k in _INTERESTING_TOOL_FIELDS:
        v = args.get(k)
        if isinstance(v, str) and v:
            return v if len(v) <= 80 else (v[:77] + "...")
    return ""


def _process_event(ev: Any, state: StreamState) -> str | None:
    """Map one cursor_sdk event → OpenAI-style content chunk text (or None).

    Returns the text to emit as a content delta, or None to skip the event.
    Mutates state.usage / saw_any_text / turn_ended_cleanly as needed.
    Unknown event types are recorded once for end-of-stream logging.
    """
    etype = getattr(ev, "type", None)

    if etype == "text-delta":
        text = getattr(ev, "text", "") or ""
        if text:
            state.saw_any_text = True
            return text
        return None

    if etype == "tool-call-started":
        return format_tool_started(getattr(ev, "tool_call", None))

    if etype == "tool-call-completed":
        tc = getattr(ev, "tool_call", None)
        status = tc.get("status") if isinstance(tc, dict) else None
        return format_tool_completed(tc, status) or None

    if etype == "turn-ended":
        usage = getattr(ev, "usage", None)
        if usage:
            state.usage = dict(usage) if not isinstance(usage, dict) else usage
        state.turn_ended_cleanly = True
        return None

    # Intentionally dropped: thinking-delta, step-started/completed,
    # token-delta, partial-tool-call, user-message-appended.
    if etype in (
        "thinking-delta", "step-started", "step-completed", "token-delta",
        "partial-tool-call", "user-message-appended",
    ):
        return None

    # Anything else is a renamed/new event type — record once.
    if etype:
        state.unknown_event_types.add(str(etype))
    return None


async def _iter_with_keepalive(run, interval: float = _KEEPALIVE_INTERVAL_S):
    """Wrap ``run.stream()`` and emit ("keepalive", None) entries every
    `interval` seconds of silence."""
    aiter = run.stream().__aiter__()
    while True:
        try:
            ev = await asyncio.wait_for(aiter.__anext__(), timeout=interval)
        except asyncio.TimeoutError:
            yield ("keepalive", None)
            continue
        except StopAsyncIteration:
            return
        yield ("event", ev)


async def cursor_stream_to_sse(run, state: StreamState) -> AsyncIterator[str]:
    """Iterate a cursor_sdk AsyncRun and yield OpenAI SSE chunks."""
    yield sse_chunk(state, delta={"role": "assistant", "content": ""})

    try:
        async for kind, ev in _iter_with_keepalive(run):
            if kind == "keepalive":
                yield sse_keepalive()
                continue
            delta_text = _process_event(ev, state)
            if delta_text:
                yield sse_chunk(state, delta={"content": delta_text})
            if state.turn_ended_cleanly:
                break
    except Exception as exc:
        log.exception("stream aborted: %s", type(exc).__name__)
        state.finish_reason = "error"
        # Surface a brief error annotation so the user sees *something*.
        yield sse_chunk(state, delta={"content": f"\n\n_[stream error: {type(exc).__name__}]_"})

    # Empty-response guard: if cursor renamed events, we may have streamed
    # zero text but still seen turn-ended. Flag that as an error so Hermes
    # doesn't silently accept a blank assistant reply.
    if not state.saw_any_text and state.finish_reason == "stop":
        state.finish_reason = "error"
        log.error(
            "stream completed with no text; unknown events: %s",
            sorted(state.unknown_event_types) or "<none>",
        )
    elif state.unknown_event_types:
        log.info("dropped unknown event types: %s", sorted(state.unknown_event_types))

    if state.include_usage and state.usage:
        # OpenAI streaming usage chunk: empty choices, top-level usage.
        payload = {
            "id": state.completion_id,
            "object": "chat.completion.chunk",
            "created": state.created,
            "model": state.model,
            "choices": [],
            "usage": state.usage,
        }
        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    yield sse_chunk(state, finish_reason=state.finish_reason)
    yield sse_done()


async def cursor_run_to_blocking(run, state: StreamState) -> dict[str, Any]:
    """Non-streaming: drain the run, return one synthesized JSON object."""
    text_parts: list[str] = []
    try:
        async for ev in run.stream():
            delta = _process_event(ev, state)
            if delta:
                text_parts.append(delta)
            if state.turn_ended_cleanly:
                break
    except Exception as exc:
        log.exception("blocking run aborted: %s", type(exc).__name__)
        state.finish_reason = "error"
        text_parts.append(f"\n\n[stream error: {type(exc).__name__}]")

    if not state.saw_any_text and state.finish_reason == "stop":
        state.finish_reason = "error"
        log.error(
            "blocking run completed with no text; unknown events: %s",
            sorted(state.unknown_event_types) or "<none>",
        )
    elif state.unknown_event_types:
        log.info("dropped unknown event types: %s", sorted(state.unknown_event_types))

    content = "".join(text_parts).strip()
    return {
        "id": state.completion_id,
        "object": "chat.completion",
        "created": state.created,
        "model": state.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": state.finish_reason,
            }
        ],
        "usage": state.usage
        or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
