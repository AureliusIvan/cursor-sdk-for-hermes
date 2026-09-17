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
import collections
import hashlib
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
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
    cursor_stream_body_to_sse,
    cursor_stream_to_sse,
    latest_user_text,
    new_completion_id,
    render_initial_prompt,
    render_resume_text,
    sse_chunk,
    sse_finalize,
    sse_role_opener,
    system_content_hash,
)

log = logging.getLogger("hermes-cursor-proxy.app")

# ---- auth-validation cache -----------------------------------------------
# Keyed by SHA-256(api_key). Values: (is_valid: bool, expires_at: float).
# TTL is 60 s for both positive and negative results.
#
# Implemented as an OrderedDict with a 256-entry LRU cap. On read we call
# move_to_end() to mark recency; on insert we evict the oldest entry when
# we would exceed 256.
#
# Thread/concurrency safety: Python's GIL makes individual dict operations
# (get, __setitem__, pop, move_to_end) atomic at the bytecode level. This
# function is always called from async request handlers that run on the same
# event-loop thread, so there is no concurrent mutation. No asyncio.Lock is
# needed here — adding one would be dead weight and would create false
# contention under high request rates.
_AUTH_CACHE: collections.OrderedDict[str, tuple[bool, float]] = collections.OrderedDict()
_AUTH_CACHE_TTL = 60.0
_AUTH_CACHE_MAX = 256

_ALLOWED_MODELS = ("composer-2.5", "composer-fast")
_STRICT_MODELS = os.environ.get("HERMES_CURSOR_PROXY_STRICT_MODELS", "").strip() in ("1", "true", "yes")

# ---- bridge auto-relaunch ------------------------------------------------
# A single lock ensures that if multiple concurrent requests all detect a
# dead bridge simultaneously, only the first one relaunches it; the rest wait
# and then inherit the fresh client.
_bridge_relaunch_lock = asyncio.Lock()

# Requests for the same conversation must not race a cache migration, agent
# resume, or clean-turn write. Keep one lock per active conversation and a
# reference count so idle locks do not accumulate indefinitely.
_conversation_locks: dict[str, asyncio.Lock] = {}
_conversation_lock_users: dict[str, int] = {}


@dataclass
class _ConversationLockLease:
    key: str
    lock: asyncio.Lock
    released: bool = False


async def _acquire_conversation_lock(key: str) -> _ConversationLockLease:
    # All callers run on the proxy's single asyncio event-loop thread. Keep
    # the map update free of awaits so cancellation cannot interrupt it.
    lock = _conversation_locks.setdefault(key, asyncio.Lock())
    _conversation_lock_users[key] = _conversation_lock_users.get(key, 0) + 1
    try:
        await lock.acquire()
    except BaseException:
        _drop_conversation_lock_user(key, lock)
        raise
    return _ConversationLockLease(key, lock)


def _drop_conversation_lock_user(key: str, lock: asyncio.Lock) -> None:
    if _conversation_locks.get(key) is not lock:
        return
    users = _conversation_lock_users.get(key)
    if users is None:
        return
    users -= 1
    if users:
        _conversation_lock_users[key] = users
    else:
        _conversation_lock_users.pop(key, None)
        _conversation_locks.pop(key, None)


def _release_conversation_lock(lease: _ConversationLockLease) -> None:
    if lease.released:
        return
    lease.released = True
    if lease.lock.locked():
        lease.lock.release()
    _drop_conversation_lock_user(lease.key, lease.lock)


class _ConversationLockedStreamingResponse(StreamingResponse):
    """Release a conversation lease even when ASGI send() disconnects."""

    def __init__(self, response: StreamingResponse, lease: _ConversationLockLease) -> None:
        super().__init__(
            response.body_iterator,
            status_code=response.status_code,
            media_type=response.media_type,
            background=response.background,
        )
        # Preserve the exact headers, including repeated headers, from the
        # response built by the chat handler.
        self.raw_headers = response.raw_headers
        self._conversation_lease = lease

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                close = getattr(self.body_iterator, "aclose", None)
                if close is not None:
                    await close()
            except Exception:
                log.exception("stream body cleanup failed")
            finally:
                _release_conversation_lock(self._conversation_lease)


# ---- observability counters ----------------------------------------------
# Module-level so /metrics, /health, and the lifespan can read them without
# threading them through every callsite. All writes happen on the asyncio
# event-loop thread, so no lock is needed (single-op dict mutations are
# GIL-safe).
@dataclass
class _BridgeStats:
    """Operational counters surfaced via /health and /metrics."""

    # Bridge subprocess lifecycle
    bridge_launches_total: int = 0      # incl. the initial launch at startup
    bridge_relaunches_total: int = 0    # subset: relaunches after a detected death
    last_relaunch_ts: float = 0.0       # unix seconds; 0 if never
    last_relaunch_cause: str = ""       # "keepalive" | "request-create" | "request-send" | ""
    current_bridge_started_ts: float = 0.0  # for "uptime since last (re)launch"

    # Keepalive task
    keepalive_iterations_total: int = 0
    last_keepalive_ok_ts: float = 0.0
    keepalive_consecutive_failures: int = 0  # reset on each success; trips an ERROR at N

    # Stream errors
    stream_died_total: int = 0
    session_poison_recoveries_total: int = 0
    # Invisible cold-start replay: stream died before any content reached the
    # client, so we recreated the agent and re-streamed. User saw no error.
    replay_recoveries_total: int = 0

    # In-flight (best-effort; useful for soak-test correlation)
    requests_in_flight: int = 0


# Threshold at which keepalive failures escalate from WARNING to ERROR.
# Five consecutive failures (50s with default 10s interval) means the
# relaunch path itself is broken — something to page on, not paper over.
_KEEPALIVE_FAIL_THRESHOLD = 5


def _record_relaunch(cause: str) -> None:
    """Bump relaunch counters with structured logging."""
    stats: _BridgeStats = app.state.stats
    now = time.time()
    uptime = now - stats.current_bridge_started_ts if stats.current_bridge_started_ts else 0.0
    stats.bridge_relaunches_total += 1
    stats.bridge_launches_total += 1
    stats.last_relaunch_ts = now
    stats.last_relaunch_cause = cause
    stats.current_bridge_started_ts = now
    log.warning(
        "bridge_relaunched cause=%s prior_uptime_s=%.1f in_flight=%d total_relaunches=%d",
        cause, uptime, stats.requests_in_flight, stats.bridge_relaunches_total,
    )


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
        HTTPException: 400 if path contains null bytes / is otherwise
            malformed, is not absolute, is not a directory, or is not
            under any allowlisted root.
    """
    try:
        candidate = Path(raw_header.strip())
    except (ValueError, OSError) as exc:
        raise HTTPException(400, f"x-workspace is not a valid path: {exc}") from exc
    if not candidate.is_absolute():
        raise HTTPException(400, f"x-workspace must be an absolute path: {raw_header!r}")
    try:
        resolved = candidate.resolve()
    except (ValueError, OSError) as exc:
        raise HTTPException(400, f"x-workspace could not be resolved: {exc}") from exc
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


# Keepalive cadence for the background ping task. The bridge subprocess
# closes idle gRPC HTTP/2 streams under some unknown transport timeout
# (manifests as "RemoteProtocolError: peer closed connection" on the next
# real call). A cheap ~10s ping keeps the connection warm. Disable by
# setting HERMES_CURSOR_PROXY_KEEPALIVE_S=0.
_KEEPALIVE_PING_S = float(os.environ.get("HERMES_CURSOR_PROXY_KEEPALIVE_S", "10"))


async def _bridge_keepalive_loop(app_: FastAPI) -> None:
    """Background task: ping() the bridge every _KEEPALIVE_PING_S seconds.

    On ping failure, ``_ensure_bridge_alive`` is invoked to relaunch. This
    means a dead bridge is detected and replaced even when no user request
    is in flight, so the next request lands on a healthy bridge.

    Maintains a consecutive-failure counter; if it crosses
    ``_KEEPALIVE_FAIL_THRESHOLD`` we escalate to ERROR (the relaunch path
    itself is broken — programming bug, not a transient).
    """
    if _KEEPALIVE_PING_S <= 0:
        log.info("bridge keepalive disabled (HERMES_CURSOR_PROXY_KEEPALIVE_S=0)")
        return
    while True:
        try:
            await asyncio.sleep(_KEEPALIVE_PING_S)
            stats: _BridgeStats = app_.state.stats
            stats.keepalive_iterations_total += 1
            client = getattr(app_.state, "sdk_client", None)
            if client is None:
                continue
            try:
                await asyncio.wait_for(client.ping(), timeout=2.0)
                stats.last_keepalive_ok_ts = time.time()
                stats.keepalive_consecutive_failures = 0
            except (Exception, asyncio.TimeoutError) as exc:
                # NOTE: asyncio.CancelledError is BaseException, not Exception,
                # so it's NOT caught here — it propagates to the outer except
                # CancelledError and we exit cleanly. Verified by python-pro
                # review round 4.
                stats.keepalive_consecutive_failures += 1
                level_warning = stats.keepalive_consecutive_failures < _KEEPALIVE_FAIL_THRESHOLD
                logger = log.warning if level_warning else log.error
                logger(
                    "keepalive_failure consecutive=%d type=%s",
                    stats.keepalive_consecutive_failures, type(exc).__name__,
                )
                try:
                    await _ensure_bridge_alive(app_, cause="keepalive")
                except Exception:
                    log.exception("keepalive-driven bridge relaunch failed")
        except asyncio.CancelledError:
            return
        except Exception:
            # Catch-all so a transient bug in the loop body doesn't kill the
            # task. We still bump the failure counter so it's visible in
            # /metrics — silent forever-loops were a real round-4 risk.
            try:
                stats = app_.state.stats
                stats.keepalive_consecutive_failures += 1
            except Exception:
                pass
            log.exception("keepalive loop iteration crashed; continuing")


@asynccontextmanager
async def lifespan(app: FastAPI):
    cwd = _resolve_cwd()
    allowlist = _resolve_workspace_allowlist(cwd)
    log.info("launching cursor-sdk bridge in workspace=%s", cwd)
    log.info("workspace allowlist: %s", [str(p) for p in allowlist])
    stats = _BridgeStats()
    app.state.stats = stats
    client = await AsyncClient.launch_bridge(workspace=str(cwd))
    app.state.sdk_client = client
    app.state.cwd = cwd
    app.state.workspace_allowlist = allowlist
    stats.bridge_launches_total = 1
    stats.current_bridge_started_ts = time.time()
    keepalive_task = asyncio.create_task(_bridge_keepalive_loop(app))
    app.state.keepalive_task = keepalive_task
    try:
        yield
    finally:
        log.info("shutting down cursor-sdk bridge")
        keepalive_task.cancel()
        try:
            await keepalive_task
        except (asyncio.CancelledError, Exception):
            pass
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


@app.middleware("http")
async def _track_in_flight(request: Request, call_next):
    """Maintain requests_in_flight for /metrics correlation.

    Only counts the chat-completions path — that's the only request type
    where in-flight count is interesting (health/models/metrics are cheap).
    """
    stats = getattr(app.state, "stats", None)
    is_chat = request.url.path == "/v1/chat/completions"
    if is_chat and stats is not None:
        stats.requests_in_flight += 1
    try:
        return await call_next(request)
    finally:
        if is_chat and stats is not None:
            stats.requests_in_flight = max(0, stats.requests_in_flight - 1)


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


# ---- bridge health / auto-relaunch ---------------------------------------


async def _ensure_bridge_alive(app_: FastAPI, *, cause: str = "unknown") -> AsyncClient:
    """Probe the bridge via ping(); relaunch it under the lock if dead.

    Multiple concurrent callers that all detect a dead bridge will queue on
    ``_bridge_relaunch_lock``. The first relaunches and swaps
    ``app.state.sdk_client``; subsequent callers re-probe the now-fresh
    client and return immediately.

    Returns:
        A live ``AsyncClient`` (either the existing one or a freshly launched
        replacement).
    """
    async with _bridge_relaunch_lock:
        client: AsyncClient = app_.state.sdk_client
        try:
            # A half-dead bridge can hang for many seconds on TCP timeout. Bound
            # ping() so we don't serialize every in-flight request behind one
            # slow probe. 2s is well above the local-loopback healthy round-trip.
            await asyncio.wait_for(client.ping(), timeout=2.0)
            return client
        except (Exception, asyncio.TimeoutError):
            pass  # bridge is dead — fall through to relaunch

        workspace = str(app_.state.cwd)
        log.warning("bridge subprocess died, relaunching at %s", workspace)
        try:
            await client.aclose()
        except Exception:
            log.debug("aclose of dead bridge raised (expected)", exc_info=True)

        new_client = await AsyncClient.launch_bridge(workspace=workspace)
        app_.state.sdk_client = new_client
        _record_relaunch(cause)
        return new_client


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
async def health() -> dict[str, Any]:
    ready = getattr(app.state, "sdk_client", None) is not None
    stats: _BridgeStats | None = getattr(app.state, "stats", None)
    body: dict[str, Any] = {"status": "ok" if ready else "starting"}
    if stats is not None:
        now = time.time()
        # If keepalive hasn't run recently it's stuck — expose so external
        # monitoring can flag (default keepalive 10s → stale > 30s = bad).
        stale_after = max(3.0 * _KEEPALIVE_PING_S, 30.0) if _KEEPALIVE_PING_S > 0 else None
        keepalive_stale = (
            stale_after is not None
            and stats.last_keepalive_ok_ts > 0
            and (now - stats.last_keepalive_ok_ts) > stale_after
        )
        body["keepalive"] = {
            "enabled": _KEEPALIVE_PING_S > 0,
            "interval_s": _KEEPALIVE_PING_S,
            "iterations": stats.keepalive_iterations_total,
            "last_ok_age_s": (now - stats.last_keepalive_ok_ts) if stats.last_keepalive_ok_ts else None,
            "consecutive_failures": stats.keepalive_consecutive_failures,
            "stale": keepalive_stale,
        }
        body["bridge"] = {
            "launches": stats.bridge_launches_total,
            "relaunches": stats.bridge_relaunches_total,
            "uptime_s": (now - stats.current_bridge_started_ts) if stats.current_bridge_started_ts else None,
            "last_relaunch_cause": stats.last_relaunch_cause or None,
        }
    return body


@app.get("/metrics")
async def metrics() -> dict[str, Any]:
    """Operational counters in a JSON shape any scraper can read.

    Kept JSON rather than Prometheus text format because the proxy is local
    and the consumer is the user, not a metrics pipeline. Easy to curl + jq.
    """
    stats: _BridgeStats | None = getattr(app.state, "stats", None)
    if stats is None:
        raise HTTPException(503, "proxy starting, stats not initialised yet")
    now = time.time()
    return {
        "bridge_launches_total": stats.bridge_launches_total,
        "bridge_relaunches_total": stats.bridge_relaunches_total,
        "bridge_uptime_s": (now - stats.current_bridge_started_ts) if stats.current_bridge_started_ts else 0.0,
        "bridge_last_relaunch_cause": stats.last_relaunch_cause,
        "bridge_last_relaunch_age_s": (now - stats.last_relaunch_ts) if stats.last_relaunch_ts else None,
        "keepalive_iterations_total": stats.keepalive_iterations_total,
        "keepalive_consecutive_failures": stats.keepalive_consecutive_failures,
        "keepalive_last_ok_age_s": (now - stats.last_keepalive_ok_ts) if stats.last_keepalive_ok_ts else None,
        "stream_died_total": stats.stream_died_total,
        "session_poison_recoveries_total": stats.session_poison_recoveries_total,
        "replay_recoveries_total": stats.replay_recoveries_total,
        "requests_in_flight": stats.requests_in_flight,
        "auth_cache_size": len(_AUTH_CACHE),
    }


def _auth_cache_key(api_key: str) -> str:
    """Return a SHA-256 hex digest of the key — never store the raw key."""
    return hashlib.sha256(api_key.encode()).hexdigest()


async def _validate_api_key_cached(sdk_client: AsyncClient, api_key: str) -> bool:
    """Validate api_key via client.me(), with 60 s TTL LRU cache.

    Cache is capped at ``_AUTH_CACHE_MAX`` entries (256). The OrderedDict
    is maintained in LRU order: reads move the entry to the end; inserts
    evict the oldest entry when the cap is exceeded.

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
            _AUTH_CACHE.move_to_end(cache_key)
            return is_valid
        # Expired — evict and re-probe.
        _AUTH_CACHE.pop(cache_key, None)

    try:
        await sdk_client.me(api_key=api_key)
        result = True
    except cursor_errors.AuthenticationError:
        result = False

    _AUTH_CACHE[cache_key] = (result, now + _AUTH_CACHE_TTL)
    _AUTH_CACHE.move_to_end(cache_key)
    # Evict oldest entries while over the cap.
    while len(_AUTH_CACHE) > _AUTH_CACHE_MAX:
        _AUTH_CACHE.popitem(last=False)
    return result


@app.get("/v1/models")
async def list_models(req: Request) -> Any:
    sdk_client: AsyncClient | None = getattr(app.state, "sdk_client", None)
    if sdk_client is None:
        return _openai_error(503, "proxy starting, retry shortly", "internal_error")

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
    if not isinstance(body, dict):
        return await _chat_completions(req)
    messages = body.get("messages") or []
    if (
        not isinstance(messages, list)
        or not messages
        or not all(isinstance(message, dict) for message in messages)
    ):
        return await _chat_completions(req)

    key = sessions.conv_key(messages)
    conversation_lease = await _acquire_conversation_lock(key)
    try:
        response = await _chat_completions(req)
    except BaseException:
        _release_conversation_lock(conversation_lease)
        raise

    if isinstance(response, StreamingResponse):
        return _ConversationLockedStreamingResponse(response, conversation_lease)
    else:
        _release_conversation_lock(conversation_lease)
    return response


async def _chat_completions(req: Request) -> Any:
    sdk_client: AsyncClient | None = getattr(app.state, "sdk_client", None)
    if sdk_client is None:
        return _openai_error(503, "proxy starting, retry shortly", "internal_error")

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

    cwd: Path = app.state.cwd
    allowlist: list[Path] = app.state.workspace_allowlist

    # Resolve per-request workspace override from x-workspace header.
    workspace_header = req.headers.get("x-workspace", "").strip()
    request_cwd: Path
    if workspace_header:
        request_cwd = _validate_workspace_header(workspace_header, allowlist)
    else:
        request_cwd = cwd

    # Resolve reasoning_effort once — needed for both create and resume paths.
    _VALID_REASONING_EFFORTS = {"low", "medium", "high"}
    reasoning_effort = body.get("reasoning_effort")
    model_params: list[ModelParameterValue] = []
    if reasoning_effort is not None:
        if reasoning_effort in _VALID_REASONING_EFFORTS:
            model_params.append(ModelParameterValue(id="thinking", value=reasoning_effort))
            log.info("reasoning_effort=%s → ModelParameterValue(thinking)", reasoning_effort)
        else:
            log.info("unknown reasoning_effort=%r — ignoring", reasoning_effort)

    # Cursor exposes one SDK model id (`composer-2.5`) with a `fast` param.
    # Default is fast=true (bills as composer-2.5-fast). Hermes users picking
    # `composer-2.5` expect Standard — force fast=false unless they asked for
    # the legacy alias `composer-fast`.
    if model_id == "composer-fast":
        model_id = "composer-2.5"
        model_params.append(ModelParameterValue(id="fast", value="true"))
    elif model_id == "composer-2.5":
        model_params.append(ModelParameterValue(id="fast", value="false"))

    billing_model = (
        "composer-2.5-fast"
        if any(p.id == "fast" and str(p.value).lower() == "true" for p in model_params)
        else model_id
    )

    # Build the ModelSelection used for both create and every send().
    model_selection = ModelSelection(
        id=model_id,
        params=model_params or None,
    )

    key = sessions.conv_key(messages)
    cached_agent_id, cached_model, cached_model_version = await asyncio.to_thread(
        sessions.get_state, key,
    )
    if cached_agent_id and (
        cached_model_version != sessions.MODEL_SCHEMA_VERSION
        or cached_model != billing_model
    ):
        log.info(
            "legacy or changed billing tier (%s, version=%s → %s); dropping cached agent",
            cached_model,
            cached_model_version,
            billing_model,
        )
        await asyncio.to_thread(sessions.forget, key)
        cached_agent_id = None

    # Detect mid-session system-prompt drift. We compute the current request's
    # system hash, compare to the one stored at cold-start, and propagate a
    # response header so the caller knows their system mutations were ignored.
    current_system_hash = system_content_hash(messages)
    system_mutated = False
    if cached_agent_id:
        stored_hash = await asyncio.to_thread(sessions.get_system_hash, key)
        if stored_hash and current_system_hash and stored_hash != current_system_hash:
            system_mutated = True
            log.info(
                "system prompt changed since cold-start (stored=%s current=%s); "
                "Composer keeps its first-turn system context",
                stored_hash[:12], current_system_hash[:12],
            )

    agent = None
    send_text: str = ""  # populated in either resume or create branch below
    _resumed = False
    if cached_agent_id:
        if workspace_header:
            log.info(
                "x-workspace=%s ignored for resumed agent_id=%s (workspace is fixed at create time)",
                request_cwd,
                cached_agent_id,
            )
        try:
            agent = await sdk_client.resume_agent(cached_agent_id)
            send_text = render_resume_text(messages)
            if not send_text:
                # No user message in a resume turn would mean re-rendering the
                # whole transcript (incl. system block) into a running Composer
                # agent — Composer would re-process it as a new opener, wasting
                # cost and confusing context. Reject loudly instead.
                raise HTTPException(
                    400,
                    "resume turn has no user message; cannot proceed without one",
                )
            log.info("resume agent_id=%s key=%s", cached_agent_id, key[:12])
            _resumed = True
        except HTTPException:
            raise
        except Exception as exc:
            log.warning("resume failed (%s); falling back to create", type(exc).__name__)
            await asyncio.to_thread(sessions.forget, key)
            agent = None
            # We're now effectively cold-starting; any drift comparison
            # done against the (forgotten) cached session is no longer
            # meaningful. Reset so the response doesn't carry a stale
            # X-Hermes-System-Mutated header.
            system_mutated = False

    if agent is None:
        # Bridge can also die between requests (idle gRPC connection
        # truncated). Wrap create_agent in the same relaunch-and-retry as
        # send: on NetworkError, ensure the bridge is alive and try once more.
        async def _create_fresh() -> Any:
            return await sdk_client.create_agent(
                model=model_selection,
                api_key=api_key,
                local=LocalAgentOptions(cwd=str(request_cwd)),
                name="hermes-session",
            )
        try:
            agent = await _create_fresh()
        except cursor_errors.NetworkError as exc:
            log.warning("create_agent NetworkError (%s) — relaunching bridge", type(exc).__name__)
            fresh_client = await _ensure_bridge_alive(app, cause="request-create")
            sdk_client = fresh_client
            agent = await sdk_client.create_agent(
                model=model_selection,
                api_key=api_key,
                local=LocalAgentOptions(cwd=str(request_cwd)),
                name="hermes-session",
            )
        send_text = render_initial_prompt(messages)
        log.info("create agent_id=%s model=%s cwd=%s key=%s", agent.agent_id, billing_model, request_cwd, key[:12])
        _resumed = False

    state = StreamState(
        completion_id=new_completion_id(),
        model=billing_model,
        created=int(time.time()),
        include_usage=include_usage,
    )

    # Re-attach the full ModelSelection (including params) on every send:
    # resumed local agents lose their original ModelSelection and the SDK
    # errors out with "Local SDK agents require an explicit model" otherwise.
    # Passing params= here also ensures reasoning_effort is honoured on
    # every turn, not only on cold-start.
    send_opts = SendOptions(model=model_selection)

    # --- cache-poisoning resilience on resume path ---
    # resume_agent() can succeed while the agent_id is actually stale on
    # Cursor's side; agent.send() then raises NotFoundError, BadRequestError,
    # or InternalServerError. When that happens on a resumed agent we treat
    # the cache entry as poisoned, forget it, and fall back to a fresh create.
    _RESUME_POISON_ERRORS = (
        cursor_errors.NotFoundError,
        cursor_errors.BadRequestError,
        cursor_errors.InternalServerError,
    )

    async def _do_send_with_poison_guard() -> Any:
        nonlocal agent, _resumed, send_text, send_opts
        try:
            run = await agent.send(send_text, send_opts)  # type: ignore[union-attr]
            return run
        except _RESUME_POISON_ERRORS as exc:
            if not _resumed:
                # Fresh create that fails — propagate normally.
                raise
            # Poisoned cache entry on a resumed agent — discard and recreate.
            app.state.stats.session_poison_recoveries_total += 1
            log.warning(
                "poison_recovery cached_agent_id=%s exc=%s",
                cached_agent_id, type(exc).__name__,
            )
            await asyncio.to_thread(sessions.forget, key)
            try:
                await agent.close()
            except Exception:
                pass
            # Recreate from scratch.
            new_agent = await sdk_client.create_agent(
                model=model_selection,
                api_key=api_key,
                local=LocalAgentOptions(cwd=str(request_cwd)),
                name="hermes-session",
            )
            agent = new_agent
            send_text = render_initial_prompt(messages)
            _resumed = False
            log.info(
                "retry create agent_id=%s model=%s cwd=%s key=%s",
                agent.agent_id, model_id, request_cwd, key[:12],
            )
            return await agent.send(send_text, send_opts)

    # --- bridge NetworkError retry ---
    # If the bridge subprocess died silently (e.g. the old run.wait() bug),
    # all SDK calls raise NetworkError("All connection attempts failed").
    # We detect this, relaunch the bridge under _bridge_relaunch_lock, then
    # retry the entire agent create+send sequence once.  Only ONE retry is
    # attempted; if the second attempt also fails we propagate normally.
    _BRIDGE_DEAD_MARKER = "All connection attempts failed"

    async def _run_with_bridge_retry() -> Any:
        nonlocal agent, sdk_client
        try:
            return await _do_send_with_poison_guard()
        except cursor_errors.NetworkError as exc:
            if _BRIDGE_DEAD_MARKER not in str(exc):
                raise
            log.warning("NetworkError suggests dead bridge — attempting relaunch")
            fresh_client = await _ensure_bridge_alive(app, cause="request-send")
            sdk_client = fresh_client
            # Close the stale agent handle (best-effort).
            try:
                await agent.close()
            except Exception:
                pass
            # Re-create the agent on the fresh client.
            new_agent = await fresh_client.create_agent(
                model=model_selection,
                api_key=api_key,
                local=LocalAgentOptions(cwd=str(request_cwd)),
                name="hermes-session",
            )
            agent = new_agent
            send_text_retry = render_initial_prompt(messages)
            log.info(
                "bridge-retry create agent_id=%s model=%s",
                agent.agent_id, model_id,
            )
            return await agent.send(send_text_retry, send_opts)

    # Initial snapshot of agent_id. `agent` may be rebound later by the
    # retry/poison/replay paths; each of those paths re-snapshots these two
    # via nonlocal. The initial assignment exists so that _persist_if_clean's
    # finally block always has valid references even if the send() that lives
    # inside gen() (streaming path) raises before stream body starts.
    final_agent = agent
    final_agent_id = agent.agent_id

    async def _persist_if_clean() -> None:
        # Only persist on a clean turn-ended; otherwise the next request
        # would resume into a broken/empty agent.
        stats: _BridgeStats = app.state.stats
        if state.turn_ended_cleanly:
            # Pass system_hash only when this is the cold-start turn (no
            # cached agent at request entry). For resume turns we pass an
            # empty string so the NULLIF in sessions.put preserves the
            # original hash via COALESCE — we want to detect drift from
            # cold-start, not from prior turn.
            sys_hash_to_store = current_system_hash if not _resumed else ""
            await asyncio.to_thread(
                sessions.put, key, final_agent_id, billing_model, sys_hash_to_store,
            )
        elif state.stream_died and cached_agent_id is not None:
            # Bridge died mid-stream. The agent we just used (resumed or
            # freshly-created) is now untrustworthy. Forget the cached
            # mapping so the next turn cold-starts cleanly instead of
            # hitting the poison-guard on resume.
            log.warning("stream died mid-flight — forgetting cached agent_id=%s",
                        cached_agent_id)
            stats.stream_died_total += 1
            await asyncio.to_thread(sessions.forget, key)
        try:
            await final_agent.close()
        except Exception:
            log.exception("agent.close failed")

    # Build response headers; surface system-prompt drift if detected.
    resp_headers: dict[str, str] = {}
    if system_mutated:
        # Tells the caller (Hermes) that its system message changed since
        # this conversation began and is being ignored. The header is
        # advisory — no protocol action expected.
        resp_headers["X-Hermes-System-Mutated"] = "ignored"

    # --- invisible cold-start replay ---
    # If the first stream attempt dies before any content reaches the client
    # (Mode A: bridge generation mismatch; Mode B: Cursor server-side GC of
    # idle agents), we forget the cached agent_id, cold-start a fresh agent,
    # and re-stream. The client sees only added latency, never an error.
    # Capped at ONE replay; a second failure surfaces normally.
    async def _cold_start_replay() -> Any:
        """Discard the current (broken) agent + cached mapping, create a
        fresh agent on a live bridge, send the initial prompt, return a new
        run handle.

        Rebinds the outer ``agent`` / ``final_agent`` / ``final_agent_id`` so
        _persist_if_clean closes and persists the NEW (replayed) handle, not
        the broken original.
        """
        nonlocal agent, _resumed, sdk_client, final_agent, final_agent_id
        app.state.stats.replay_recoveries_total += 1
        log.warning(
            "invisible_replay key=%s prior_agent_id=%s",
            key[:12], getattr(agent, "agent_id", "?"),
        )
        await asyncio.to_thread(sessions.forget, key)
        # Best-effort close of the (likely dead) prior agent handle.
        try:
            await agent.close()
        except Exception:
            pass
        # Ensure bridge is alive before we try to create on it.
        fresh_client = await _ensure_bridge_alive(app, cause="replay")
        sdk_client = fresh_client
        new_agent = await fresh_client.create_agent(
            model=model_selection,
            api_key=api_key,
            local=LocalAgentOptions(cwd=str(request_cwd)),
            name="hermes-session",
        )
        agent = new_agent
        final_agent = new_agent
        final_agent_id = new_agent.agent_id
        _resumed = False
        replay_send_text = render_initial_prompt(messages)
        log.info(
            "replay create agent_id=%s model=%s key=%s",
            agent.agent_id, model_id, key[:12],
        )
        return await agent.send(replay_send_text, send_opts)

    if stream:
        async def gen():
            # Rebind these via nonlocal: agent may be replaced by
            # _run_with_bridge_retry's relaunch path or by _do_send_with_poison_guard
            # below, in which case we need _persist_if_clean to close/persist the
            # latest one — not the stale handle captured at function entry.
            nonlocal final_agent, final_agent_id
            try:
                # TTFB optimization: emit the role-opener BEFORE awaiting the
                # send() round-trip. The opener carries no content from `run`
                # (just state.completion_id / model / created, all set above),
                # so it's safe to ship eagerly. Clients see the assistant bubble
                # open immediately while agent.send() runs in parallel —
                # shaves the send() latency (~100–500ms) off perceived TTFB.
                yield sse_role_opener(state)
                try:
                    run = await _run_with_bridge_retry()
                except Exception as exc:
                    # send() failed after retry + poison-guard. We've already
                    # shipped the role-opener so a clean HTTP error response is
                    # no longer possible — emit an in-stream error marker and
                    # finalize. Pre-stream errors are rare in practice (auth
                    # surfaces in /v1/models, bridge NetworkError already
                    # retries inside _run_with_bridge_retry).
                    log.warning(
                        "send failed inside stream (%s) — emitting in-stream error",
                        type(exc).__name__,
                    )
                    state.finish_reason = "error"
                    yield sse_chunk(state, delta={
                        "content": f"\n\n_[stream error: {type(exc).__name__}]_",
                    })
                    for chunk in sse_finalize(state):
                        yield chunk
                    return
                # Re-snapshot after a successful send — retry/poison paths
                # inside _run_with_bridge_retry may have rebound `agent`.
                final_agent = agent
                final_agent_id = agent.agent_id
                # Attempt 1: original run.
                async for chunk in cursor_stream_body_to_sse(run, state, req=req):
                    yield chunk
                # Replay path: only when body died before any content AND
                # the client is still connected (no point replaying for a
                # client that walked away).
                if state.recoverable_failure:
                    # Reset transient flags so attempt 2 is judged fresh.
                    state.recoverable_failure = False
                    state.stream_died = False
                    try:
                        replay_run = await _cold_start_replay()
                    except Exception as exc:
                        # Replay setup itself failed — surface a normal error.
                        log.warning(
                            "replay setup failed (%s) — surfacing original error",
                            type(exc).__name__,
                        )
                        state.finish_reason = "error"
                        yield sse_chunk(state, delta={
                            "content": "\n\n_[stream error: NetworkError]_",
                        })
                    else:
                        # _cold_start_replay() already rebound final_agent /
                        # final_agent_id via nonlocal; nothing to do here.
                        async for chunk in cursor_stream_body_to_sse(
                            replay_run, state, req=req,
                        ):
                            yield chunk
                        # If even the replay died early, surface it now —
                        # we won't try a 3rd time.
                        if state.recoverable_failure:
                            state.finish_reason = "error"
                            yield sse_chunk(state, delta={
                                "content": "\n\n_[stream error: NetworkError]_",
                            })
                # Finalize once, regardless of replay path.
                for chunk in sse_finalize(state):
                    yield chunk
            finally:
                await _persist_if_clean()

        stream_headers = {
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
            **resp_headers,
        }
        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers=stream_headers,
        )

    # --- blocking path with replay ---
    # Send synchronously here: blocking clients receive a single JSON payload
    # and have no notion of TTFB, so we keep the original ordering and let any
    # send() error surface as a real HTTP error response (vs. the streaming
    # path which has to embed errors mid-stream because the role-opener has
    # already been shipped).
    run = await _run_with_bridge_retry()
    final_agent = agent
    final_agent_id = agent.agent_id
    try:
        payload = await cursor_run_to_blocking(run, state, req=req)
        if state.recoverable_failure:
            state.recoverable_failure = False
            state.stream_died = False
            try:
                replay_run = await _cold_start_replay()
                # _cold_start_replay() already rebound final_agent /
                # final_agent_id via nonlocal.
                payload = await cursor_run_to_blocking(replay_run, state, req=req)
            except Exception as exc:
                log.warning(
                    "blocking replay failed (%s) — returning error payload",
                    type(exc).__name__,
                )
                state.finish_reason = "error"
                # Synthesize a minimal error payload mirroring bridge.py's shape.
                payload = {
                    "id": state.completion_id,
                    "object": "chat.completion",
                    "created": state.created,
                    "model": state.model,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant",
                                    "content": "[stream error: NetworkError]"},
                        "finish_reason": "error",
                    }],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                              "total_tokens": 0},
                }
    finally:
        await _persist_if_clean()
    return JSONResponse(payload, headers=resp_headers)
