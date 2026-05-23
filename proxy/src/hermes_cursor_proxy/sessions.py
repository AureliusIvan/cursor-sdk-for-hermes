"""Conversation → Cursor agent_id cache.

Hermes sends the full chat history on every request. We map the *prior*
history (everything except the final user message) to a Cursor `agent_id`
so the next turn can `AsyncAgent.resume(agent_id)` instead of recreating
the agent and re-feeding the whole transcript.

Backing store is a single sqlite file under $HERMES_CURSOR_PROXY_HOME
(defaults to ~/.cache/hermes-cursor-proxy/sessions.db). Pure key/value;
no schema migrations to worry about.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

_DEFAULT_HOME = Path.home() / ".cache" / "hermes-cursor-proxy"
_LOCK = threading.Lock()


def _db_path() -> Path:
    home = Path(os.environ.get("HERMES_CURSOR_PROXY_HOME", str(_DEFAULT_HOME)))
    home.mkdir(parents=True, exist_ok=True)
    return home / "sessions.db"


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(_db_path(), isolation_level=None, check_same_thread=False)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS sessions ("
        "  key TEXT PRIMARY KEY,"
        "  agent_id TEXT NOT NULL,"
        "  model TEXT,"
        "  updated_at INTEGER NOT NULL"
        ")"
    )
    return conn


def conv_key(messages: Iterable[dict[str, Any]]) -> str:
    """Hash a conversation prefix (everything before the final user turn).

    We strip the trailing user message because that *is* the current ask;
    the prior turns are what identifies "the same conversation as last time".
    """
    msgs = list(messages)
    if msgs and msgs[-1].get("role") == "user":
        prior = msgs[:-1]
    else:
        prior = msgs
    # Only role + content; ignore name/tool_call_id/etc which Hermes may
    # decorate but don't change conversation identity.
    payload = json.dumps(
        [{"role": m.get("role"), "content": m.get("content")} for m in prior],
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get(key: str) -> str | None:
    with _LOCK, _conn() as conn:
        row = conn.execute(
            "SELECT agent_id FROM sessions WHERE key = ?", (key,)
        ).fetchone()
    return row[0] if row else None


def put(key: str, agent_id: str, model: str | None = None) -> None:
    with _LOCK, _conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO sessions(key, agent_id, model, updated_at) "
            "VALUES (?, ?, ?, ?)",
            (key, agent_id, model, int(time.time())),
        )


def forget(key: str) -> None:
    with _LOCK, _conn() as conn:
        conn.execute("DELETE FROM sessions WHERE key = ?", (key,))
