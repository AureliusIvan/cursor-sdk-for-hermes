"""Entry point: `python -m hermes_cursor_proxy` or `hermes-cursor-proxy`."""

from __future__ import annotations

import logging
import os
import sys

import uvicorn

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("HERMES_CURSOR_PROXY_LOG", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    host = os.environ.get("HERMES_CURSOR_PROXY_HOST", "127.0.0.1")
    if host not in _LOOPBACK_HOSTS:
        # The proxy is unauthenticated; binding off-loopback would expose an
        # OpenAI endpoint to anything on the LAN. Refuse loudly.
        print(
            f"hermes-cursor-proxy: refusing to bind to non-loopback host "
            f"{host!r}. Allowed: {sorted(_LOOPBACK_HOSTS)}",
            file=sys.stderr,
        )
        raise SystemExit(2)

    port = int(os.environ.get("HERMES_CURSOR_PROXY_PORT", "8765"))
    uvicorn.run(
        "hermes_cursor_proxy.app:app",
        host=host,
        port=port,
        log_level="info",
        access_log=False,
    )


if __name__ == "__main__":
    main()
