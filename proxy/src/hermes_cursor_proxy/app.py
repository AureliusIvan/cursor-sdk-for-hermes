"""FastAPI app exposing OpenAI chat-completions backed by cursor-sdk."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from cursor_sdk import AsyncAgent, LocalAgentOptions, ModelSelection

from . import sessions
from .bridge import (
    StreamState,
    cursor_run_to_blocking,
    cursor_stream_to_sse,
    latest_user_text,
    new_completion_id,
    render_initial_prompt,
)

log = logging.getLogger("hermes-cursor-proxy")

_ALLOWED_MODELS = ("composer-2.5", "composer-fast")

app = FastAPI(title="hermes-cursor-proxy", version="0.1.0")


def _resolve_api_key(req: Request) -> str:
    auth = req.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        key = auth.split(None, 1)[1].strip()
        if key:
            return key
    key = os.environ.get("CURSOR_API_KEY", "").strip()
    if key:
        return key
    raise HTTPException(
        status_code=401,
        detail="No Cursor API key: send Authorization: Bearer <key> or export CURSOR_API_KEY.",
    )


def _resolve_cwd() -> Path:
    raw = os.environ.get("HERMES_CURSOR_PROXY_CWD") or os.getcwd()
    p = Path(raw).expanduser()
    if not p.is_dir():
        raise HTTPException(500, f"HERMES_CURSOR_PROXY_CWD does not exist: {p}")
    return p


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {"id": m, "object": "model", "created": now, "owned_by": "cursor"}
            for m in _ALLOWED_MODELS
        ],
    }


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat_completions(req: Request) -> Any:
    body = await req.json()
    messages = body.get("messages") or []
    if not isinstance(messages, list) or not messages:
        raise HTTPException(400, "messages must be a non-empty list")

    model_id = body.get("model") or "composer-2.5"
    if model_id not in _ALLOWED_MODELS:
        # Don't be strict — let Cursor reject if invalid, but log.
        log.info("non-standard model requested: %s", model_id)

    stream = bool(body.get("stream"))
    api_key = _resolve_api_key(req)
    cwd = _resolve_cwd()

    key = sessions.conv_key(messages)
    cached_agent_id = sessions.get(key)

    if cached_agent_id:
        try:
            agent = await AsyncAgent.resume(cached_agent_id, api_key=api_key)
            send_text = latest_user_text(messages) or render_initial_prompt(messages)
            log.info("resume agent_id=%s", cached_agent_id)
        except Exception as exc:
            log.warning("resume failed (%s); falling back to fresh create", exc)
            sessions.forget(key)
            cached_agent_id = None

    if not cached_agent_id:
        agent = await AsyncAgent.create(
            model=ModelSelection(id=model_id),
            api_key=api_key,
            local=LocalAgentOptions(cwd=str(cwd)),
            name="hermes-session",
        )
        send_text = render_initial_prompt(messages)
        log.info("create agent_id=%s model=%s", agent.agent_id, model_id)

    state = StreamState(
        completion_id=new_completion_id(),
        model=model_id,
        created=int(time.time()),
    )

    run = await agent.send(send_text)

    if stream:
        async def gen():
            try:
                async for chunk in cursor_stream_to_sse(run, state):
                    yield chunk
            finally:
                # Persist agent_id for the next turn even if the client
                # disconnects mid-stream — the run still produced state.
                sessions.put(key, agent.agent_id, model=model_id)

        return StreamingResponse(gen(), media_type="text/event-stream")

    payload = await cursor_run_to_blocking(run, state)
    sessions.put(key, agent.agent_id, model=model_id)
    return JSONResponse(payload)
