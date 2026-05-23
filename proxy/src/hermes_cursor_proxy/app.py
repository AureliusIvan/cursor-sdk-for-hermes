"""FastAPI app exposing OpenAI chat-completions backed by cursor-sdk.

One ``AsyncClient`` is spawned at startup via ``launch_bridge`` (which fires
a long-running bridge subprocess) and reused across requests. Per-request we
either ``client.resume_agent(agent_id)`` from our sqlite cache, or
``client.create_agent(...)`` if cold. Agents are closed after every run so
we don't leak handles.

Composer runs its own tools internally; we surface them as inline text
annotations instead of synthesising Hermes-side ``tool_calls``.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from cursor_sdk import AsyncClient, LocalAgentOptions, ModelParameterValue, ModelSelection, SendOptions
from cursor_sdk import errors as cursor_errors

from . import sessions
from .bridge import (
    StreamState,
    cursor_run_to_blocking,
    cursor_stream_to_sse,
    latest_user_text,
    new_completion_id,
    render_initial_prompt,
    render_resume_text,
)

log = logging.getLogger("hermes-cursor-proxy.app")

# ---- auth-validation cache -----------------------------------------------
# Keyed by SHA-256(api_key). Values: (is_valid: bool, expires_at: float).
# TTL is 60 s for both positive and negative results.
_AUTH_CACHE: dict[str, tuple[bool, float]] = {}
_AUTH_CACHE_TTL = 60.0

_ALLOWED_MODELS = ("composer-2.5", "composer-fast")
_STRICT_MODELS = os.environ.get("HERMES_CURSOR_PROXY_STRICT_MODELS", "").strip() in ("1", "true", "yes")


def _resolve_cwd() -> Path:
    raw = os.environ.get("HERMES_CURSOR_PROXY_CWD", "").strip()
    if not raw:
        raise RuntimeError(
            "HERMES_CURSOR_PROXY_CWD is required — set it to the repo/dir "
            "Composer should operate on. Refusing to default to the proxy's "
            "own cwd (would expose your entire home dir to Composer)."
        )
    p = Path(raw).expanduser()
    if not p.is_dir():
        raise RuntimeError(f"HERMES_CURSOR_PROXY_CWD does not exist: {p}")
    return p


def _resolve_workspace_allowlist(default_cwd: Path) -> list[Path]:
    """Return the list of allowed workspace roots from the env, or [default_cwd]."""
    raw = os.environ.get("HERMES_CURSOR_PROXY_WORKSPACE_ALLOWLIST", "").strip()
    if not raw:
        return [default_cwd.resolve()]
    roots: list[Path] = []
    for entry in raw.split(":"):
        entry = entry.strip()
        if entry:
            roots.append(Path(entry).resolve())
    return roots if roots else [default_cwd.resolve()]


def _validate_workspace_header(raw_header: str, allowlist: list[Path]) -> Path:
    """Validate the x-workspace header value.

    Args:
        raw_header: The raw string from the request header.
        allowlist: Pre-resolved list of allowed root paths.

    Returns:
        Resolved, validated Path.

    Raises:
        HTTPException: 400 if path is not absolute, not a directory, or not
            under any allowlisted root.
    """
    candidate = Path(raw_header.strip())
    if not candidate.is_absolute():
        raise HTTPException(400, f"x-workspace must be an absolute path: {raw_header!r}")
    resolved = candidate.resolve()
    if not resolved.is_dir():
        raise HTTPException(400, f"x-workspace does not exist or is not a directory: {resolved}")
    for root in allowlist:
        if resolved == root or resolved.is_relative_to(root):
            return resolved
    raise HTTPException(
        400,
        f"x-workspace {resolved} is not within any allowed workspace root. "
        f"Set HERMES_CURSOR_PROXY_WORKSPACE_ALLOWLIST to permit it.",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    cwd = _resolve_cwd()
    allowlist = _resolve_workspace_allowlist(cwd)
    log.info("launching cursor-sdk bridge in workspace=%s", cwd)
    log.info("workspace allowlist: %s", [str(p) for p in allowlist])
    client = await AsyncClient.launch_bridge(workspace=str(cwd))
    app.state.sdk_client = client
    app.state.cwd = cwd
    app.state.workspace_allowlist = allowlist
    try:
        yield
    finally:
        log.info("shutting down cursor-sdk bridge")
        try:
            await client.shutdown()
        except Exception:
            log.exception("client.shutdown failed")
        try:
            await client.aclose()
        except Exception:
            log.exception("client.aclose failed")
        sessions.shutdown()


app = FastAPI(title="hermes-cursor-proxy", version="0.1.0", lifespan=lifespan)


# ---- OpenAI-shaped error envelope ----------------------------------------


def _openai_error(status: int, message: str, etype: str = "invalid_request_error",
                  code: str | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": etype, "code": code}},
    )


@app.exception_handler(HTTPException)
async def _http_exception_handler(_req: Request, exc: HTTPException) -> JSONResponse:
    etype = "invalid_request_error" if exc.status_code < 500 else "internal_error"
    return _openai_error(exc.status_code, str(exc.detail), etype)


@app.exception_handler(RequestValidationError)
async def _validation_handler(_req: Request, exc: RequestValidationError) -> JSONResponse:
    return _openai_error(400, f"invalid request body: {exc.errors()}", "invalid_request_error")


# Map cursor_sdk error classes → (http_status, openai_error_type). The
# message returned to the caller is just the class name; the full exception
# string may contain headers (and thus the API key) and is logged but not
# echoed back.
_CURSOR_ERROR_MAP: tuple[tuple[type, int, str], ...] = (
    (cursor_errors.AuthenticationError, 401, "authentication_error"),
    (cursor_errors.PermissionDeniedError, 403, "permission_error"),
    (cursor_errors.RateLimitError, 429, "rate_limit_error"),
    (cursor_errors.NotFoundError, 404, "not_found_error"),
    (cursor_errors.BadRequestError, 400, "invalid_request_error"),
    (cursor_errors.APITimeoutError, 504, "timeout_error"),
    (cursor_errors.NetworkError, 502, "network_error"),
    (cursor_errors.InternalServerError, 502, "upstream_error"),
)


@app.exception_handler(Exception)
async def _unhandled_handler(_req: Request, exc: Exception) -> JSONResponse:
    # Never leak the exception's str() — it may include headers (with API
    # keys) from underlying SDK errors. Log full trace; return type-name only.
    for cls, status, etype in _CURSOR_ERROR_MAP:
        if isinstance(exc, cls):
            log.warning("cursor error: %s", type(exc).__name__)
            return _openai_error(status, type(exc).__name__, etype)
    log.exception("unhandled error: %s", type(exc).__name__)
    return _openai_error(500, type(exc).__name__, "internal_error")


# ---- request helpers -----------------------------------------------------


def _resolve_api_key(req: Request) -> str:
    """Resolve which API key to forward to cursor-sdk.

    Precedence: env > Authorization header. The proxy is loopback-only and
    single-user, so the locally-configured key (managed by the user via the
    systemd env file) is the source of truth. Callers like Hermes don't
    typically know the real Cursor key — they only know whatever they
    stashed for the provider, which may be a placeholder. Letting that win
    over our env-side key produces a confusing 401 from Cursor.

    Set HERMES_CURSOR_PROXY_REQUIRE_BEARER=1 to invert this (header wins, env
    is the fallback) for cases where the caller really is authoritative.
    """
    header_wins = os.environ.get("HERMES_CURSOR_PROXY_REQUIRE_BEARER", "").strip() in ("1", "true", "yes")
    env_key = os.environ.get("CURSOR_API_KEY", "").strip()
    auth = req.headers.get("authorization", "")
    bearer = ""
    if auth.lower().startswith("bearer "):
        bearer = auth.split(None, 1)[1].strip()

    if header_wins:
        if bearer:
            return bearer
        if env_key:
            log.info("api-key: env (header missing in HEADER_WINS mode)")
            return env_key
    else:
        if env_key:
            if bearer and bearer != env_key:
                log.info("api-key: env (overriding caller's Bearer)")
            return env_key
        if bearer:
            return bearer

    raise HTTPException(
        status_code=401,
        detail="No Cursor API key: send Authorization: Bearer <key> or set CURSOR_API_KEY.",
    )


# ---- routes --------------------------------------------------------------


@app.get("/health")
async def health() -> dict[str, str]:
    ready = getattr(app.state, "sdk_client", None) is not None
    return {"status": "ok" if ready else "starting"}


def _auth_cache_key(api_key: str) -> str:
    """Return a SHA-256 hex digest of the key — never store the raw key."""
    return hashlib.sha256(api_key.encode()).hexdigest()


async def _validate_api_key_cached(sdk_client: AsyncClient, api_key: str) -> bool:
    """Validate api_key via client.me(), with 60 s TTL cache for both outcomes.

    Returns True if valid, False if AuthenticationError.
    Raises for other SDK errors (network, server, etc.) so the caller can
    propagate a meaningful status rather than pretending auth passed.
    """
    cache_key = _auth_cache_key(api_key)
    now = time.monotonic()
    entry = _AUTH_CACHE.get(cache_key)
    if entry is not None:
        is_valid, expires_at = entry
        if now < expires_at:
            return is_valid
        # Expired — evict and re-probe.
        _AUTH_CACHE.pop(cache_key, None)

    try:
        await sdk_client.me(api_key=api_key)
        _AUTH_CACHE[cache_key] = (True, now + _AUTH_CACHE_TTL)
        return True
    except cursor_errors.AuthenticationError:
        _AUTH_CACHE[cache_key] = (False, now + _AUTH_CACHE_TTL)
        return False


@app.get("/v1/models")
async def list_models(req: Request) -> Any:
    sdk_client: AsyncClient = app.state.sdk_client
    api_key = _resolve_api_key(req)

    valid = await _validate_api_key_cached(sdk_client, api_key)
    if not valid:
        return _openai_error(401, "AuthenticationError", "authentication_error")

    now = int(time.time())
    return JSONResponse({
        "object": "list",
        "data": [
            {"id": m, "object": "model", "created": now, "owned_by": "cursor"}
            for m in _ALLOWED_MODELS
        ],
    })


@app.post("/v1/chat/completions")
async def chat_completions(req: Request) -> Any:
    body = await req.json()
    messages = body.get("messages") or []
    if not isinstance(messages, list) or not messages:
        raise HTTPException(400, "messages must be a non-empty list")

    model_id = body.get("model") or "composer-2.5"
    if model_id not in _ALLOWED_MODELS:
        if _STRICT_MODELS:
            raise HTTPException(400, f"unknown model: {model_id}")
        log.info("non-standard model requested: %s", model_id)

    stream = bool(body.get("stream"))
    include_usage = bool(
        (body.get("stream_options") or {}).get("include_usage")
    )
    api_key = _resolve_api_key(req)

    sdk_client: AsyncClient = app.state.sdk_client
    cwd: Path = app.state.cwd
    allowlist: list[Path] = app.state.workspace_allowlist

    # Resolve per-request workspace override from x-workspace header.
    workspace_header = req.headers.get("x-workspace", "").strip()
    request_cwd: Path
    if workspace_header:
        request_cwd = _validate_workspace_header(workspace_header, allowlist)
    else:
        request_cwd = cwd

    key = sessions.conv_key(messages)
    cached_agent_id = await asyncio.to_thread(sessions.get, key)

    agent = None
    if cached_agent_id:
        if workspace_header:
            log.info(
                "x-workspace=%s ignored for resumed agent_id=%s (workspace is fixed at create time)",
                request_cwd,
                cached_agent_id,
            )
        try:
            agent = await sdk_client.resume_agent(cached_agent_id)
            send_text = render_resume_text(messages) or render_initial_prompt(messages)
            log.info("resume agent_id=%s key=%s", cached_agent_id, key[:12])
        except Exception as exc:
            log.warning("resume failed (%s); falling back to create", type(exc).__name__)
            await asyncio.to_thread(sessions.forget, key)
            agent = None

    if agent is None:
        _VALID_REASONING_EFFORTS = {"low", "medium", "high"}
        reasoning_effort = body.get("reasoning_effort")
        model_params: list[ModelParameterValue] | None = None
        if reasoning_effort is not None:
            if reasoning_effort in _VALID_REASONING_EFFORTS:
                model_params = [ModelParameterValue(id="thinking", value=reasoning_effort)]
                log.info("reasoning_effort=%s → ModelParameterValue(thinking)", reasoning_effort)
            else:
                log.info("unknown reasoning_effort=%r — ignoring", reasoning_effort)
        model_selection = (
            ModelSelection(id=model_id, params=model_params)
            if model_params is not None
            else ModelSelection(id=model_id)
        )
        agent = await sdk_client.create_agent(
            model=model_selection,
            api_key=api_key,
            local=LocalAgentOptions(cwd=str(request_cwd)),
            name="hermes-session",
        )
        send_text = render_initial_prompt(messages)
        log.info("create agent_id=%s model=%s cwd=%s key=%s", agent.agent_id, model_id, request_cwd, key[:12])

    state = StreamState(
        completion_id=new_completion_id(),
        model=model_id,
        created=int(time.time()),
        include_usage=include_usage,
    )

    # Re-attach the model on every send: resumed local agents lose their
    # original ModelSelection and the SDK errors out with "Local SDK agents
    # require an explicit model" otherwise. Harmless on cold-start (agent
    # was created with the same model already).
    run = await agent.send(send_text, SendOptions(model=ModelSelection(id=model_id)))

    async def _persist_if_clean() -> None:
        # Only persist on a clean turn-ended; otherwise the next request
        # would resume into a broken/empty agent.
        if state.turn_ended_cleanly:
            await asyncio.to_thread(sessions.put, key, agent.agent_id, model=model_id)
        try:
            await agent.close()
        except Exception:
            log.exception("agent.close failed")

    if stream:
        async def gen():
            try:
                async for chunk in cursor_stream_to_sse(run, state, req=req):
                    yield chunk
            finally:
                await _persist_if_clean()

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    try:
        payload = await cursor_run_to_blocking(run, state, req=req)
    finally:
        await _persist_if_clean()
    return JSONResponse(payload)
