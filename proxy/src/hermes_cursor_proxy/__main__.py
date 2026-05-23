"""Entry point: `python -m hermes_cursor_proxy` or `hermes-cursor-proxy`."""

from __future__ import annotations

import logging
import os

import uvicorn


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("HERMES_CURSOR_PROXY_LOG", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    host = os.environ.get("HERMES_CURSOR_PROXY_HOST", "127.0.0.1")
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
