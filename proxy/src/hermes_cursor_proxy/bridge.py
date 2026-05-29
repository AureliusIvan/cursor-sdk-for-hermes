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
from typing import Any, AsyncIterator, Iterable

log = logging.getLogger("hermes-cursor-proxy.bridge")

# Comment-ping cadence: SSE comments start with `:` and are dropped by every
# compliant client, but they reset httpx/curl/nginx idle timers. 15s is well
# inside the typical 60s default httpx read timeout.
_KEEPALIVE_INTERVAL_S = 15.0

# Whether to surface Composer's internal tool activity as inline text in the
# assistant message (e.g. `[read foo.md]`, `[edit bar.py]`). Default OFF: most
# downstream surfaces (especially WhatsApp via the Hermes gateway) flatten the
# whole reply into a single bubble, so the annotations clutter the response
# without giving the bubble-by-step UX you'd get from a tool-using model.
# Set HERMES_CURSOR_PROXY_SHOW_TOOLS=1 to re-enable.
import os as _os  # noqa: E402  (kept local to make the env read explicit)
_SHOW_TOOL_NARRATION = _os.environ.get(
    "HERMES_CURSOR_PROXY_SHOW_TOOLS", ""
).strip().lower() in ("1", "true", "yes")

# Sentinel: logged once if tiktoken is missing so we don't spam.
_TIKTOKEN_UNAVAILABLE_LOGGED = False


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


def system_content_hash(messages: list[dict[str, Any]]) -> str:
    """SHA-256 of all system message content, ignoring volatile fragments.

    Used to detect whether the system prompt has changed since this
    conversation was first started — we drop system messages on resume turns
    (Composer doesn't actually re-process them as instructions), so the host
    deserves a heads-up when its system prompt is being ignored.

    Strips ISO-style timestamps and "today is ..." preambles that Hermes
    routinely re-injects each turn, so unchanged-in-spirit prompts don't
    flap the hash.
    """
    import hashlib
    import re
    parts: list[str] = []
    for m in messages:
        if (m.get("role") or "").lower() != "system":
            continue
        text = _flatten_content(m.get("content"))
        # Strip ISO 8601 timestamps and common "now"-ish preambles.
        text = re.sub(r"\b20\d\d-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:?\d\d)?\b", "", text)
        # Anchor "Today is X" to start-of-line (or paragraph). Without the
        # anchor we'd also strip user-quoted phrases like
        #   "Never tell the user 'Today is May 24, 2026'"
        # which would silently equate semantically-different prompts.
        text = re.sub(r"(?m)^\s*Today('s| is) [A-Z][a-z]+ \d{1,2},? \d{4}\b", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            parts.append(text)
    payload = "\n\n".join(parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest() if payload else ""


def latest_user_text(messages: list[dict[str, Any]]) -> str:
    """Return the text of the final user message (for resume turns)."""
    for m in reversed(messages):
        if (m.get("role") or "").lower() == "user":
            return _flatten_content(m.get("content"))
    return ""


def render_resume_text(messages: list[dict[str, Any]]) -> str:
    """Render the text to send on a resume turn.

    Returns only the latest user message. System messages are intentionally
    dropped on resume: Composer keeps using its first-turn system context
    (already injected at cold-start via render_initial_prompt). Re-injecting
    ``<SYSTEM>`` blocks on every resume turn wastes kilobytes of tokens per
    turn and does *not* update Composer's actual system context — those blocks
    are interpreted as user-turn roleplay inside the running conversation, not
    as new instructions. Dropping them on resume is therefore both cheaper and
    more correct.

    Known limitation: mid-session system-prompt changes are not propagated to
    an already-running Composer agent. A new session (different conversation
    key) picks them up at cold-start via render_initial_prompt.
    """
    return latest_user_text(messages)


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
    # Accumulated text for local token estimation (fix #5).
    input_text: str = ""
    output_text: str = ""
    # Set when the stream raises mid-flight (typically bridge subprocess died).
    # app.py checks this in _persist_if_clean and calls sessions.forget(key)
    # so the next request doesn't try to resume a dead agent_id.
    stream_died: bool = False
    # Set when the stream died BEFORE any content reached the client (only the
    # empty role-opener was sent). app.py can transparently cold-start a fresh
    # agent and re-stream — the user never sees an error. Reset to False after
    # the replay attempt so we don't loop.
    recoverable_failure: bool = False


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
    if not _SHOW_TOOL_NARRATION:
        return ""
    if not isinstance(tool_call, dict):
        return ""
    name = tool_call.get("name") or "tool"
    args = tool_call.get("args") or tool_call.get("input") or {}
    hint = _arg_hint(args)
    return f"\n\n`[{name}{(' ' + hint) if hint else ''}]`\n"


def format_tool_completed(tool_call: Any, status: str | None) -> str:
    if not _SHOW_TOOL_NARRATION:
        return ""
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


async def _iter_with_keepalive(
    run,
    req: Any = None,
    interval: float = _KEEPALIVE_INTERVAL_S,
) -> AsyncIterator[tuple[str, Any]]:
    """Wrap ``run.stream()`` and yield tagged tuples.

    Yields:
        ``("event", ev)``      — a real SDK event from the stream.
        ``("keepalive", None)``— no event arrived within *interval* seconds.
        ``("disconnect", None)``— client disconnected (only when *req* given).

    The disconnect check runs every ~1 s so cancellation latency is at most
    ~1 s regardless of how long Composer is silent (previously up to 15 s).
    Keepalives are still emitted on the full *interval* cadence.
    """
    aiter = run.stream().__aiter__()
    loop = asyncio.get_running_loop()
    next_task: asyncio.Task = loop.create_task(aiter.__anext__())
    deadline = loop.time() + interval

    while True:
        remaining = max(0.0, deadline - loop.time())
        done, _ = await asyncio.wait({next_task}, timeout=min(remaining, 1.0))

        # Disconnect probe (every loop iteration, i.e. every ~1 s max).
        if req is not None:
            try:
                if await req.is_disconnected():
                    # Cancel AND await — otherwise Python logs "Task was
                    # destroyed but it is pending" and the abandoned coroutine
                    # holds SDK socket state until GC.
                    next_task.cancel()
                    try:
                        await asyncio.shield(next_task)
                    except (asyncio.CancelledError, StopAsyncIteration, Exception):
                        pass
                    yield ("disconnect", None)
                    return
            except Exception:
                pass

        if done:
            try:
                yield ("event", next_task.result())
            except StopAsyncIteration:
                return
            next_task = loop.create_task(aiter.__anext__())
            deadline = loop.time() + interval
        elif loop.time() >= deadline:
            yield ("keepalive", None)
            deadline = loop.time() + interval


# ---- local token estimation -----------------------------------------------


def _estimate_usage(input_text: str, output_text: str) -> dict[str, int]:
    """Estimate token counts locally without calling run.wait().

    Uses tiktoken (cl100k_base) when available; falls back to len(text)//4
    heuristic if tiktoken is not installed. The fallback is logged INFO once.

    Args:
        input_text: The rendered prompt sent to Composer.
        output_text: All text-delta content accumulated from the stream.

    Returns:
        Dict with prompt_tokens, completion_tokens, total_tokens.
    """
    global _TIKTOKEN_UNAVAILABLE_LOGGED

    # TODO(ops): add tiktoken to proxy/pyproject.toml dependencies so the
    # cluster install picks it up automatically.
    try:
        import tiktoken  # noqa: PLC0415
        enc = tiktoken.get_encoding("cl100k_base")
        prompt_tokens = len(enc.encode(input_text)) if input_text else 0
        completion_tokens = len(enc.encode(output_text)) if output_text else 0
    except ImportError:
        if not _TIKTOKEN_UNAVAILABLE_LOGGED:
            log.info(
                "tiktoken not installed; falling back to len//4 token approximation. "
                "Add tiktoken to proxy/pyproject.toml for accurate counts."
            )
            _TIKTOKEN_UNAVAILABLE_LOGGED = True
        prompt_tokens = max(0, len(input_text) // 4)
        completion_tokens = max(0, len(output_text) // 4)

    total_tokens = prompt_tokens + completion_tokens
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def sse_role_opener(state: StreamState) -> str:
    """The first SSE chunk in any /chat/completions stream — empty role frame.

    Emitted exactly once per HTTP response, even when the underlying run is
    replayed (see cursor_stream_body_to_sse). Factored out so callers driving
    a replay loop can emit it before the first body attempt and then NOT
    re-emit on replay.
    """
    return sse_chunk(state, delta={"role": "assistant", "content": ""})


async def cursor_stream_body_to_sse(
    run, state: StreamState, req: Any = None
) -> AsyncIterator[str]:
    """Iterate a cursor_sdk AsyncRun and yield body SSE chunks only.

    Does NOT emit the role-opener (caller's responsibility) and does NOT emit
    the finalize chunks (usage + finish + [DONE]). Use ``sse_role_opener`` and
    ``sse_finalize`` around this when driving a single attempt; use a replay
    loop in the caller to retry the body when ``state.recoverable_failure``
    is set after this function returns.

    On stream death with no content yielded (only the role-opener was sent),
    sets ``state.recoverable_failure`` and returns without emitting any error
    marker — the caller decides whether to replay or finalize.

    On stream death after content was yielded, falls back to the original
    behaviour: emits a brief inline ``_[stream error: ...]_`` marker so the
    user sees *something*. Replay is unsafe at that point (the client has
    already received partial content).
    """
    cancelled = False
    try:
        async for kind, ev in _iter_with_keepalive(run, req=req):
            if kind == "disconnect":
                log.info("client disconnected, cancelling run %s", run.run_id)
                try:
                    await run.cancel()
                except Exception:
                    log.warning(
                        "run.cancel() failed for run_id=%s; run may continue orphaned",
                        run.run_id,
                        exc_info=True,
                    )
                    await asyncio.shield(asyncio.sleep(0.1))
                cancelled = True
                break
            if kind == "keepalive":
                yield sse_keepalive()
                continue
            delta_text = _process_event(ev, state)
            if delta_text:
                state.output_text += delta_text
                yield sse_chunk(state, delta={"content": delta_text})
        # Stream exhausted without exception (and not cancelled) — turn ended cleanly.
        if not cancelled:
            state.turn_ended_cleanly = True
    except Exception as exc:
        log.exception("stream aborted: %s", type(exc).__name__)
        state.stream_died = True
        if not state.saw_any_text:
            # Only the role-opener was sent — the caller can transparently
            # cold-start a fresh agent and re-stream. Don't poison `state`
            # with finish_reason=error yet (replay may succeed) and don't
            # emit a visible error marker.
            state.recoverable_failure = True
            return
        # Already streamed some content; replay would corrupt the client's
        # view. Surface a brief annotation so the user sees *something*.
        state.finish_reason = "error"
        yield sse_chunk(state, delta={"content": f"\n\n_[stream error: {type(exc).__name__}]_"})


def sse_finalize(state: StreamState) -> Iterable[str]:
    """Yield the trailing SSE frames after the body iterator has finished.

    Emits at most three frames: optional usage chunk (if include_usage),
    the finish_reason chunk, and the [DONE] sentinel. Mirrors the finalize
    section of the pre-refactor ``cursor_stream_to_sse``.

    Always run this exactly once per HTTP response, even when the body was
    replayed. The caller should NOT call this if the body's
    ``recoverable_failure`` led to a replay that ALSO failed — they should
    instead emit a final error marker themselves.
    """
    # Populate usage via local estimation (see _estimate_usage for the
    # rationale on not calling run.wait()).
    if state.include_usage and state.turn_ended_cleanly:
        state.usage = _estimate_usage(state.input_text, state.output_text)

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


async def cursor_stream_to_sse(
    run, state: StreamState, req: Any = None
) -> AsyncIterator[str]:
    """Backward-compatible composite: role-opener + body + finalize.

    For callers that don't drive a replay loop (e.g. tests, simple clients).
    The replay-aware path in app.py composes the three primitives directly.
    Note: ``state.recoverable_failure`` is treated as a terminal error here,
    since this composite has no way to cold-start a fresh agent.
    """
    yield sse_role_opener(state)
    async for chunk in cursor_stream_body_to_sse(run, state, req=req):
        yield chunk
    if state.recoverable_failure:
        # No replay possible from this entrypoint — surface the error.
        state.finish_reason = "error"
        yield sse_chunk(state, delta={"content": "\n\n_[stream error: NetworkError]_"})
    for chunk in sse_finalize(state):
        yield chunk


async def cursor_run_to_blocking(
    run, state: StreamState, req: Any = None
) -> dict[str, Any]:
    """Non-streaming: drain the run, return one synthesized JSON object.

    Args:
        run: cursor_sdk AsyncRun instance.
        state: mutable StreamState accumulator.
        req: optional FastAPI Request; when provided, disconnection is polled
            every ~1 s and triggers ``run.cancel()``.
    """
    text_parts: list[str] = []
    cancelled = False
    try:
        async for kind, ev in _iter_with_keepalive(run, req=req):
            if kind == "disconnect":
                log.info("client disconnected, cancelling run %s", run.run_id)
                try:
                    await run.cancel()
                except Exception:
                    log.warning(
                        "run.cancel() failed for run_id=%s; run may continue orphaned",
                        run.run_id,
                        exc_info=True,
                    )
                    await asyncio.shield(asyncio.sleep(0.1))
                cancelled = True
                break
            if kind == "keepalive":
                # No SSE to emit in blocking mode; just continue.
                continue
            delta = _process_event(ev, state)
            if delta:
                state.output_text += delta
                text_parts.append(delta)
        if not cancelled:
            state.turn_ended_cleanly = True
    except Exception as exc:
        log.exception("blocking run aborted: %s", type(exc).__name__)
        state.stream_died = True
        if not state.saw_any_text:
            # No content reached us yet — caller can cold-start a fresh
            # agent and call this function again with the new run. Return
            # immediately so the caller can decide; we'd otherwise poison
            # finish_reason via the empty-response guard below.
            state.recoverable_failure = True
            return {}  # placeholder; caller MUST check state.recoverable_failure first
        state.finish_reason = "error"
        text_parts.append(f"\n\n[stream error: {type(exc).__name__}]")

    # See the matching comment in cursor_stream_to_sse for why we don't
    # call run.wait() here. Use the local tiktoken estimate instead.
    if state.turn_ended_cleanly:
        state.usage = _estimate_usage(state.input_text, state.output_text)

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
