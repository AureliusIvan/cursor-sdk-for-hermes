"""Translate between Cursor SDK message stream and OpenAI chat-completions.

Two directions:

1. OpenAI request → Cursor input: rendering Hermes' messages list into either
   a single bootstrap prompt (cold start) or a tail-only user message (resume).
2. Cursor stream events → OpenAI SSE delta chunks. Composer's *internal* tool
   activity is surfaced as inline text annotations like ``[edit] src/foo.ts``
   so the user can see what happened, without Hermes' agent loop trying to
   execute them.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Any, AsyncIterator, Iterable


# ---- request rendering ----------------------------------------------------


def render_initial_prompt(messages: list[dict[str, Any]]) -> str:
    """Render the full conversation as a single prompt for a fresh agent.

    Used when we don't have a cached agent_id for this conversation. We
    keep system messages at the top, then a transcript, then the current
    ask, so Composer sees the same context Hermes thinks it sent.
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
    """OpenAI content can be a string or a list of parts. Normalize to str."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out: list[str] = []
        for part in content:
            if isinstance(part, dict):
                t = part.get("type")
                if t == "text":
                    out.append(part.get("text", ""))
                elif t == "input_text":
                    out.append(part.get("text", ""))
                # images/tool_use parts skipped here — cursor-sdk has its own
                # image path (SDKImage); we don't bridge that yet.
            elif isinstance(part, str):
                out.append(part)
        return "\n".join(p for p in out if p)
    return str(content)


# ---- response streaming ---------------------------------------------------


@dataclass
class StreamState:
    completion_id: str
    model: str
    created: int
    sent_role_chunk: bool = False
    saw_any_text: bool = False
    finish_reason: str = "stop"
    usage: dict[str, Any] | None = None


def new_completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def sse_chunk(state: StreamState, *, delta: dict[str, Any] | None = None,
              finish_reason: str | None = None) -> str:
    """Serialize one OpenAI chat-completions-style SSE event."""
    payload = {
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
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def sse_done() -> str:
    return "data: [DONE]\n\n"


# ---- cursor event → openai delta -----------------------------------------

# Cursor's tool_call args/result are documented as untyped/unstable. Surface
# just enough for the user to see what happened, without leaning on schema.
_INTERESTING_TOOL_FIELDS = ("path", "file", "filename", "command", "cmd", "url", "query")


def format_tool_started(tool_call: dict[str, Any]) -> str:
    name = tool_call.get("name") or "tool"
    args = tool_call.get("args") or tool_call.get("input") or {}
    hint = _arg_hint(args)
    return f"\n\n`[{name}{(' ' + hint) if hint else ''}]`\n"


def format_tool_completed(tool_call: dict[str, Any], status: str | None) -> str:
    if status and status not in ("completed", "success", "ok"):
        return f" ↳ _{status}_\n"
    return ""


def _arg_hint(args: Any) -> str:
    if not isinstance(args, dict):
        return ""
    for k in _INTERESTING_TOOL_FIELDS:
        v = args.get(k)
        if isinstance(v, str) and v:
            # truncate long commands
            return v if len(v) <= 80 else (v[:77] + "...")
    return ""


async def cursor_stream_to_sse(run, state: StreamState) -> AsyncIterator[str]:
    """Iterate a cursor_sdk AsyncRun and yield OpenAI SSE chunks.

    We discriminate by `.type` so this stays decoupled from cursor_sdk's
    class hierarchy (the event union is large and may evolve).
    """
    # Open with the role chunk that OpenAI clients expect once.
    yield sse_chunk(state, delta={"role": "assistant", "content": ""})
    state.sent_role_chunk = True

    async for ev in run.stream():
        etype = getattr(ev, "type", None)

        if etype == "text-delta":
            text = getattr(ev, "text", "") or ""
            if text:
                state.saw_any_text = True
                yield sse_chunk(state, delta={"content": text})

        elif etype == "tool-call-started":
            tc = getattr(ev, "tool_call", None) or {}
            yield sse_chunk(state, delta={"content": format_tool_started(tc)})

        elif etype == "tool-call-completed":
            tc = getattr(ev, "tool_call", None) or {}
            status = tc.get("status") if isinstance(tc, dict) else None
            ann = format_tool_completed(tc, status)
            if ann:
                yield sse_chunk(state, delta={"content": ann})

        elif etype == "turn-ended":
            usage = getattr(ev, "usage", None)
            if usage:
                state.usage = dict(usage) if not isinstance(usage, dict) else usage
            break

        # Other events (thinking-delta, step-started/completed, token-delta,
        # partial-tool-call, user-message-appended, unknown) are intentionally
        # dropped — Hermes' UI doesn't need them.

    yield sse_chunk(state, finish_reason=state.finish_reason)
    yield sse_done()


# Non-streaming variant: drain the run, return one synthesized JSON object.

async def cursor_run_to_blocking(run, state: StreamState) -> dict[str, Any]:
    text_parts: list[str] = []
    async for ev in run.stream():
        etype = getattr(ev, "type", None)
        if etype == "text-delta":
            t = getattr(ev, "text", "") or ""
            if t:
                text_parts.append(t)
        elif etype == "tool-call-started":
            tc = getattr(ev, "tool_call", None) or {}
            text_parts.append(format_tool_started(tc))
        elif etype == "tool-call-completed":
            tc = getattr(ev, "tool_call", None) or {}
            status = tc.get("status") if isinstance(tc, dict) else None
            ann = format_tool_completed(tc, status)
            if ann:
                text_parts.append(ann)
        elif etype == "turn-ended":
            usage = getattr(ev, "usage", None)
            if usage:
                state.usage = dict(usage) if not isinstance(usage, dict) else usage
            break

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
