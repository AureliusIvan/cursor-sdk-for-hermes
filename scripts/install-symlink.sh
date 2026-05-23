#!/usr/bin/env bash
# Symlink the cursor-composer plugin into ~/.hermes/plugins/model-providers/
# and the systemd unit into ~/.config/systemd/user/.
#
# Idempotent: re-running just re-points the symlinks.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# 1. Plugin symlink
HERMES_PLUGINS_DIR="${HERMES_HOME:-$HOME/.hermes}/plugins/model-providers"
mkdir -p "$HERMES_PLUGINS_DIR"
ln -snf "$REPO_ROOT/model-providers/cursor-composer" "$HERMES_PLUGINS_DIR/cursor-composer"
echo "✓ plugin → $HERMES_PLUGINS_DIR/cursor-composer"

# 2. systemd unit symlink
SYSTEMD_USER_DIR="$HOME/.config/systemd/user"
mkdir -p "$SYSTEMD_USER_DIR"
ln -snf "$REPO_ROOT/systemd/hermes-cursor-proxy.service" \
    "$SYSTEMD_USER_DIR/hermes-cursor-proxy.service"
echo "✓ unit   → $SYSTEMD_USER_DIR/hermes-cursor-proxy.service"

# 3. Env file scaffold (don't overwrite if it already has a key)
ENV_DIR="$HOME/.config/hermes-cursor-proxy"
ENV_FILE="$ENV_DIR/env"
( umask 077 && mkdir -p "$ENV_DIR" )
chmod 700 "$ENV_DIR"
if [[ ! -f "$ENV_FILE" ]]; then
    # Pick a narrow default workspace rather than $HOME so a stray
    # x-workspace request can't reach the user's whole home dir.
    if [[ -d "$HOME/Project" ]]; then
        DEFAULT_CWD="$HOME/Project"
    else
        # ~/tmp is a symlink to /tmp on some setups. Creating
        # ~/tmp/cursor-workspace then "chmod 700" only locks down the leaf,
        # not the world-writable /tmp parent. Refuse and fall back to a
        # location guaranteed to be inside $HOME proper.
        if [[ -L "$HOME/tmp" ]]; then
            echo "  ⚠ ~/tmp is a symlink — using $HOME/.local/share/cursor-workspace instead" >&2
            DEFAULT_CWD="$HOME/.local/share/cursor-workspace"
        else
            DEFAULT_CWD="$HOME/tmp/cursor-workspace"
        fi
        # install(1) creates the dir with the requested mode atomically and
        # respects -d for directories; safer than mkdir+chmod.
        install -d -m 700 "$DEFAULT_CWD"
    fi
    ( umask 077 && cat > "$ENV_FILE" <<EOF
# Hermes ↔ Cursor proxy environment.
# Set CURSOR_API_KEY to your Cursor API key (or leave blank and pass
# Authorization: Bearer <key> on each request).
CURSOR_API_KEY=

# REQUIRED: the directory Composer is allowed to operate on. The proxy
# refuses to start without this so it can't accidentally edit files in
# your whole home dir. Point at the repo you want Composer to work in.
HERMES_CURSOR_PROXY_CWD=$DEFAULT_CWD
# To let callers pick from multiple workspaces via the x-workspace header,
# uncomment and edit the allowlist below (colon-separated absolute paths).
# Only paths under one of these roots will be accepted; anything else
# returns 400. Without this, only HERMES_CURSOR_PROXY_CWD is allowed.
# HERMES_CURSOR_PROXY_WORKSPACE_ALLOWLIST=/path1:/path2

# Optional:
# HERMES_CURSOR_PROXY_PORT=8765
# HERMES_CURSOR_PROXY_NO_CACHE=1   # disable sqlite session cache
# HERMES_CURSOR_PROXY_STRICT_MODELS=1   # reject anything outside the allowlist
EOF
    )
    chmod 600 "$ENV_FILE"
    echo "✓ env    → $ENV_FILE  (edit me to add CURSOR_API_KEY + adjust _CWD)"
else
    echo "· env    → $ENV_FILE  (already exists, left alone)"
fi

systemctl --user daemon-reload
echo
echo "Next:"
echo "  1. Edit $ENV_FILE and set CURSOR_API_KEY"
echo "  2. systemctl --user enable --now hermes-cursor-proxy.service"
echo "  3. curl -s http://127.0.0.1:8765/health"
echo "  4. hermes chat -q 'hello' --provider cursor --model composer-2.5"
