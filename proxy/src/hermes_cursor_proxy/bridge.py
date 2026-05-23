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


def render_resume_text(messages: list[dict[str, Any]]) -> str:
    """Render the text to send on a resume turn.

    If the request contains system messages, prepend them as a
    ``<SYSTEM>...</SYSTEM>`` block so mid-session system-prompt updates are
    not silently dropped. If there are no system messages, returns only the
    latest user text (identical to ``latest_user_text``).
    """
    system_parts: list[str] = []
    for m in messages:
        if (m.get("role") or "").lower() == "system":
            content = _flatten_content(m.get("content"))
            if content:
                system_parts.append(content)

    user_text = latest_user_text(messages)

    if not system_parts:
        return user_text

    system_block = "<SYSTEM>\n" + "\n\n".join(system_parts) + "\n</SYSTEM>"
    if user_text:
        return system_block + "\n\n" + user_text
    return system_block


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

    ``run.stream()`` yields SDK*Message dataclasses (not the ``*Update``
    classes — those come from ``run.events()``). Each ``SDKAssistantMessage``
    carries a chunk of the response in its ``message.content`` blocks as a
    delta, so we emit each text-block's text as it arrives.

    Unknown event types are recorded once for end-of-stream logging.
    """
    etype = getattr(ev, "type", None)

    if etype == "assistant":
        msg = getattr(ev, "message", None)
        if msg is None:
            return None
        out: list[str] = []
        for block in getattr(msg, "content", ()) or ():
            btype = getattr(block, "type", None)
            if btype == "text":
                t = getattr(block, "text", "") or ""
                if t:
                    state.saw_any_text = True
                    out.append(t)
            elif btype == "tool_use":
                # Composer occasionally emits inline tool_use blocks; show
                # them as an annotation rather than as raw JSON.
                tool_call = {
                    "name": getattr(block, "name", "") or "",
                    "args": getattr(block, "input", None),
                }
                out.append(format_tool_started(tool_call))
        return "".join(out) or None

    if etype == "tool_call":
        # SDKToolUseMessage — Composer's internal tool invocation. Surface
        # as inline narration on start/completion.
        status = str(getattr(ev, "status", "") or "")
        tool_call = {
            "name": getattr(ev, "name", "") or "tool",
            "args": getattr(ev, "args", None),
        }
        if status == "running":
            return format_tool_started(tool_call)
        if status in ("completed", "error", "success", "ok"):
            return format_tool_completed(tool_call, status) or None
        return None

    if etype == "thinking":
        # Drop for now — emitting it as content would mix reasoning into the
        # final assistant message. A future iteration could surface this as
        # `delta.reasoning_content` if Hermes UI renders it.
        return None

    if etype == "status":
        # Bookend events: 'running' / 'completed' / 'error' etc. Update the
        # finish_reason on terminal status; don't emit content.
        status = str(getattr(ev, "status", "") or "").lower()
        if status in ("error", "failed", "cancelled", "canceled"):
            state.finish_reason = "error"
        return None

    if etype in ("system", "task", "user"):
        # System / task / user echo messages — not content.
        return None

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


def _map_run_result_usage(result: Any) -> dict[str, Any]:
    """Map a cursor_sdk RunResult to an OpenAI-shaped usage dict.

    RunResult carries no per-token counters — only ``duration_ms`` and the
    full response text in ``result``.  We synthesise a minimal OpenAI usage
    object so the shape is valid; callers that need real token counts should
    post-process with a local tokeniser.
    """
    # Approximate completion tokens from the result text length (rough 4-char
    # heuristic) so the field is non-zero and useful for rate-limiting math.
    result_text: str = getattr(result, "result", "") or ""
    approx_completion = max(1, len(result_text) // 4)
    return {
        "prompt_tokens": 0,
        "completion_tokens": approx_completion,
        "total_tokens": approx_completion,
    }


async def cursor_stream_to_sse(
    run, state: StreamState, req: Any = None
) -> AsyncIterator[str]:
    """Iterate a cursor_sdk AsyncRun and yield OpenAI SSE chunks.

    Args:
        run: cursor_sdk AsyncRun instance.
        state: mutable StreamState accumulator.
        req: optional FastAPI Request; when provided, disconnection is polled
            each iteration and triggers ``run.cancel()``.
    """
    yield sse_chunk(state, delta={"role": "assistant", "content": ""})

    cancelled = False
    try:
        async for kind, ev in _iter_with_keepalive(run):
            # --- cancellation check ----------------------------------------
            if req is not None:
                try:
                    disconnected = await req.is_disconnected()
                except Exception:
                    disconnected = False
                if disconnected:
                    log.info(
                        "client disconnected, cancelling run %s", run.run_id
                    )
                    try:
                        await run.cancel()
                    except Exception:
                        log.exception("run.cancel() failed")
                    cancelled = True
                    break
            # ---------------------------------------------------------------
            if kind == "keepalive":
                yield sse_keepalive()
                continue
            delta_text = _process_event(ev, state)
            if delta_text:
                yield sse_chunk(state, delta={"content": delta_text})
        # Stream exhausted without exception (and not cancelled) — turn ended cleanly.
        if not cancelled:
            state.turn_ended_cleanly = True
    except Exception as exc:
        log.exception("stream aborted: %s", type(exc).__name__)
        state.finish_reason = "error"
        # Surface a brief error annotation so the user sees *something*.
        yield sse_chunk(state, delta={"content": f"\n\n_[stream error: {type(exc).__name__}]_"})

    # NOTE: we used to call ``await run.wait()`` here to populate
    # state.usage from RunResult, but the cursor-sdk bridge subprocess
    # closes the gRPC stream as soon as run.stream() is fully consumed,
    # so wait() then errors out (NetworkError) and — worse — leaves the
    # bridge in a state where subsequent requests fail with
    # "All connection attempts failed". Until cursor-sdk exposes a way
    # to recover usage post-stream that does NOT re-open the stream,
    # we omit usage. See history at /home/ivan/tools/hermes-plugins.

    # Empty-response guard: if cursor renamed events, we may have streamed
    # zero text but still seen turn-ended. Flag that as an error so Hermes
    # doesn't silently accept a blank assistant reply.
    if not state.saw_any_text and state.finish_reason == "stop" and not cancelled:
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


async def cursor_run_to_blocking(
    run, state: StreamState, req: Any = None
) -> dict[str, Any]:
    """Non-streaming: drain the run, return one synthesized JSON object.

    Args:
        run: cursor_sdk AsyncRun instance.
        state: mutable StreamState accumulator.
        req: optional FastAPI Request; when provided, disconnection is polled
            after each event and triggers ``run.cancel()``.
    """
    text_parts: list[str] = []
    cancelled = False
    try:
        async for ev in run.stream():
            # --- cancellation check ----------------------------------------
            if req is not None:
                try:
                    disconnected = await req.is_disconnected()
                except Exception:
                    disconnected = False
                if disconnected:
                    log.info(
                        "client disconnected, cancelling run %s", run.run_id
                    )
                    try:
                        await run.cancel()
                    except Exception:
                        log.exception("run.cancel() failed")
                    cancelled = True
                    break
            # ---------------------------------------------------------------
            delta = _process_event(ev, state)
            if delta:
                text_parts.append(delta)
        if not cancelled:
            state.turn_ended_cleanly = True
    except Exception as exc:
        log.exception("blocking run aborted: %s", type(exc).__name__)
        state.finish_reason = "error"
        text_parts.append(f"\n\n[stream error: {type(exc).__name__}]")

    # See the matching comment in cursor_stream_to_sse for why we don't
    # call run.wait() here — it kills the bridge subprocess. Usage omitted.

    if not state.saw_any_text and state.finish_reason == "stop" and not cancelled:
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
