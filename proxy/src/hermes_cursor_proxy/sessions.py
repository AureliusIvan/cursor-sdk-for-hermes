"""Conversation → Cursor agent_id cache.

We map a conversation identity to a Cursor `agent_id` so the next turn can
`AsyncClient.resume_agent(agent_id)` instead of recreating the agent and
re-feeding the whole transcript every time.

**Key design.** Hermes injects fresh timestamps into the system prompt, may
compact mid-conversation, and re-sends the full history every turn. So a
naive SHA-256 of "all prior messages" would flip every turn and the resume
path would never hit. Instead, the key anchors on the *first user message*
of the conversation, which is stable for its entire lifetime. Different
conversations with identical opening lines collide — accepted risk on a
single-user laptop.

Set `HERMES_CURSOR_PROXY_NO_CACHE=1` to disable persistence entirely.

Backing store is a single sqlite file with restrictive permissions (0600,
under a 0700 parent dir) at `$HERMES_CURSOR_PROXY_HOME/sessions.db` (default
`~/.cache/hermes-cursor-proxy/`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

log = logging.getLogger("hermes-cursor-proxy.sessions")

_DEFAULT_HOME = Path.home() / ".cache" / "hermes-cursor-proxy"
MODEL_SCHEMA_VERSION = 1
_LOCK = threading.Lock()
_CONN: sqlite3.Connection | None = None


def _disabled() -> bool:
    return os.environ.get("HERMES_CURSOR_PROXY_NO_CACHE", "").strip() in ("1", "true", "yes")


def _db_path() -> Path:
    home = Path(os.environ.get("HERMES_CURSOR_PROXY_HOME", str(_DEFAULT_HOME)))
    # umask 0o077 only affects new creations; explicit chmod handles
    # pre-existing dirs/files.
    old_umask = os.umask(0o077)
    try:
        home.mkdir(parents=True, exist_ok=True)
    finally:
        os.umask(old_umask)
    try:
        os.chmod(home, 0o700)
    except OSError:
        pass
    db = home / "sessions.db"
    return db


def _conn() -> sqlite3.Connection:
    """Lazily build a single module-level connection. Safe under the asyncio
    event loop because every call site wraps it in ``asyncio.to_thread``."""
    global _CONN
    if _CONN is not None:
        return _CONN
    with _LOCK:
        if _CONN is not None:
            return _CONN
        db = _db_path()
        conn = sqlite3.connect(db, isolation_level=None, check_same_thread=False)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS sessions ("
            "  key TEXT PRIMARY KEY,"
            "  agent_id TEXT NOT NULL,"
            "  model TEXT,"
            "  model_version INTEGER,"
            "  updated_at INTEGER NOT NULL"
            ")"
        )
        # Idempotent column upgrade for model_version. Existing rows have a
        # NULL version and are treated as legacy entries by the billing-tier
        # migration in app.py.
        try:
            conn.execute("ALTER TABLE sessions ADD COLUMN model_version INTEGER")
        except sqlite3.OperationalError as exc:
            if "duplicate column name: model_version" not in str(exc).lower():
                raise
        # Idempotent column upgrade for system_hash. Only the expected
        # duplicate-column error is suppressed; other database failures must
        # reach the caller.
        try:
            conn.execute("ALTER TABLE sessions ADD COLUMN system_hash TEXT")
        except sqlite3.OperationalError as exc:
            if "duplicate column name: system_hash" not in str(exc).lower():
                raise
        try:
            os.chmod(db, 0o600)
        except OSError:
            pass
        _CONN = conn
        return conn


def conv_key(messages: Iterable[dict[str, Any]]) -> str:
    """Stable anchor key for a whole conversation.

    Strategy: SHA-256 of the **first user message** content. Survives system-
    prompt rotation, timestamp injection, compaction, and tool-result message
    insertion — all of which would invalidate a full-prefix hash but which
    Hermes does routinely.

    If no user message exists yet (system-only request), fall back to hashing
    the joined system content — this is rare and the worst case is just a
    one-time cold start.
    """
    msgs = list(messages)
    for m in msgs:
        if (m.get("role") or "").lower() == "user":
            payload = _content_str(m.get("content"))
            return "u:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()
    sys_payload = "\n\n".join(
        _content_str(m.get("content")) for m in msgs if (m.get("role") or "").lower() == "system"
    )
    return "s:" + hashlib.sha256(sys_payload.encode("utf-8")).hexdigest()


def _content_str(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return json.dumps(content, sort_keys=True, ensure_ascii=False)
    return str(content)


# ---- public API (blocking — call via asyncio.to_thread from async code) ----


def get(key: str) -> str | None:
    if _disabled():
        return None
    conn = _conn()
    with _LOCK:
        row = conn.execute(
            "SELECT agent_id FROM sessions WHERE key = ?", (key,)
        ).fetchone()
    return row[0] if row else None


def get_state(key: str) -> tuple[str | None, str | None, int | None]:
    """Return an atomic snapshot of the cached agent and billing metadata."""
    if _disabled():
        return None, None, None
    conn = _conn()
    with _LOCK:
        row = conn.execute(
            "SELECT agent_id, model, model_version FROM sessions WHERE key = ?",
            (key,),
        ).fetchone()
    return (row[0], row[1], row[2]) if row else (None, None, None)


def get_model(key: str) -> str | None:
    """Billing label stored at cold-start (e.g. composer-2.5 vs composer-2.5-fast)."""
    if _disabled():
        return None
    conn = _conn()
    with _LOCK:
        row = conn.execute(
            "SELECT model FROM sessions WHERE key = ?", (key,)
        ).fetchone()
    return row[0] if row and row[0] else None


def get_system_hash(key: str) -> str | None:
    """Return the system_hash recorded at this conversation's cold-start, or None."""
    if _disabled():
        return None
    conn = _conn()
    with _LOCK:
        row = conn.execute(
            "SELECT system_hash FROM sessions WHERE key = ?", (key,)
        ).fetchone()
    return row[0] if row and row[0] else None


def put(key: str, agent_id: str, model: str | None = None,
        system_hash: str | None = None) -> None:
    if _disabled():
        return
    conn = _conn()
    with _LOCK:
        # Preserve any existing system_hash on update (only the cold-start
        # turn writes it). NULLIF inside COALESCE handles the case where
        # the caller passes "" (system_content_hash returns "" for
        # no-system-messages requests) — without NULLIF, "" would
        # overwrite a real stored hash and permanently disable drift
        # detection for the conversation.
        conn.execute(
            "INSERT INTO sessions(key, agent_id, model, model_version, system_hash, updated_at) "
            "VALUES (?, ?, ?, ?, NULLIF(?, ''), ?) "
            "ON CONFLICT(key) DO UPDATE SET "
            "  agent_id = excluded.agent_id, "
            "  model = excluded.model, "
            "  model_version = excluded.model_version, "
            "  system_hash = COALESCE(NULLIF(excluded.system_hash, ''), sessions.system_hash), "
            "  updated_at = excluded.updated_at",
            (key, agent_id, model, MODEL_SCHEMA_VERSION, system_hash, int(time.time())),
        )


def forget(key: str) -> None:
    if _disabled():
        return
    conn = _conn()
    with _LOCK:
        conn.execute("DELETE FROM sessions WHERE key = ?", (key,))


def shutdown() -> None:
    global _CONN
    with _LOCK:
        if _CONN is not None:
            try:
                _CONN.close()
            except Exception:
                pass
            _CONN = None
