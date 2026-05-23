#!/usr/bin/env bash
# Sanity-check the cursor-composer proxy + plugin end-to-end after a
# cursor-sdk upgrade, a Hermes upgrade, or any change to this repo.
#
# Doesn't depend on Hermes — talks straight to the proxy via curl so it
# isolates "is the proxy still working" from "is Hermes still happy."
#
# Exit codes: 0 = all pass, 1 = a check failed (stderr says which).

set -euo pipefail

PROXY="${HERMES_CURSOR_PROXY_URL:-http://127.0.0.1:8765}"
KEY="${CURSOR_API_KEY:-}"
if [[ -z "$KEY" ]]; then
    # Pull from the env file the systemd unit uses, if present.
    if [[ -f "$HOME/.config/hermes-cursor-proxy/env" ]]; then
        KEY=$(grep -E '^CURSOR_API_KEY=' "$HOME/.config/hermes-cursor-proxy/env" | cut -d= -f2- || true)
    fi
fi
if [[ -z "$KEY" ]]; then
    echo "FAIL: no CURSOR_API_KEY (env or ~/.config/hermes-cursor-proxy/env)" >&2
    exit 1
fi

PASS=0; FAIL=0
ok()   { echo "  ✓ $1"; PASS=$((PASS+1)); }
bad()  { echo "  ✗ $1" >&2; FAIL=$((FAIL+1)); }
section() { echo; echo "── $1 ──"; }

section "1. proxy reachable"
if curl -sSf --max-time 5 "$PROXY/health" >/dev/null; then
    ok "/health responded"
else
    bad "/health unreachable — is the proxy running? (systemctl --user status hermes-cursor-proxy)"
    exit 1
fi

section "2. /v1/models with a valid key returns composer models"
MODELS=$(curl -sS --max-time 15 -H "Authorization: Bearer $KEY" "$PROXY/v1/models")
if echo "$MODELS" | grep -q '"composer-2.5"'; then
    ok "composer-2.5 listed"
else
    bad "composer-2.5 missing from /v1/models — response: $MODELS"
fi
if echo "$MODELS" | grep -q '"composer-fast"'; then
    ok "composer-fast listed"
else
    bad "composer-fast missing — response: $MODELS"
fi

section "3. error responses use OpenAI-shaped envelope (not FastAPI default)"
# A request missing required fields should be rejected with a 4xx, AND the body
# should be { "error": { "message": ..., "type": ..., "code": ... } } — not
# FastAPI's default {"detail": ...}, which OpenAI SDK clients can't parse.
RESP=$(curl -sS -w "\n__CODE__%{http_code}" --max-time 10 -X POST \
    "$PROXY/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $KEY" \
    -d '{"model":"composer-2.5"}')
CODE=$(echo "$RESP" | sed -n 's/.*__CODE__//p')
BODY=$(echo "$RESP" | sed '$ d')
if [[ "$CODE" =~ ^[45][0-9][0-9]$ ]]; then
    ok "malformed request rejected with $CODE"
else
    bad "expected 4xx/5xx for malformed body, got $CODE — body: $BODY"
fi
if echo "$BODY" | grep -q '"error":' && echo "$BODY" | grep -q '"type":'; then
    ok 'body contains "error":{...,"type":...} envelope'
else
    bad "missing OpenAI error envelope — body: $BODY"
fi
if echo "$BODY" | grep -q '"detail":'; then
    bad "body still contains FastAPI default \"detail\" key — body: $BODY"
else
    ok 'no leaked FastAPI "detail" key'
fi

section "4. blocking chat completion"
RESP=$(curl -sS --max-time 60 -X POST "$PROXY/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $KEY" \
    -d '{"model":"composer-2.5","messages":[{"role":"user","content":"Reply with the single word: PONG"}],"stream":false}')
if echo "$RESP" | python3 -c "import sys,json; d=json.load(sys.stdin); c=d['choices'][0]['message']['content']; sys.exit(0 if 'PONG' in c.upper() else 1)"; then
    ok "blocking call returned PONG"
else
    bad "blocking call did not return PONG — response: $RESP"
fi

section "5. streaming chat completion"
STREAM=$(curl -sS --max-time 60 -N -X POST "$PROXY/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $KEY" \
    -d '{"model":"composer-2.5","messages":[{"role":"user","content":"reply with just: ok"}],"stream":true}')
if echo "$STREAM" | grep -q '^data: \[DONE\]'; then
    ok "stream terminator [DONE] present"
else
    bad "stream missing [DONE] terminator"
fi
if echo "$STREAM" | grep -Eq '"finish_reason":\s*"stop"'; then
    ok "finish_reason=stop in final chunk"
else
    bad "no finish_reason=stop in stream — got: $(echo "$STREAM" | tail -3)"
fi

section "6. reasoning_effort forwarded (cold start, low effort to keep cost down)"
RESP=$(curl -sS --max-time 60 -X POST "$PROXY/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $KEY" \
    -d '{"model":"composer-2.5","reasoning_effort":"low","messages":[{"role":"user","content":"reply: hi"}],"stream":false}')
if echo "$RESP" | python3 -c "import sys,json; d=json.load(sys.stdin); sys.exit(0 if 'error' not in d else 1)"; then
    ok "reasoning_effort=low accepted (no error)"
else
    bad "reasoning_effort=low rejected — response: $RESP"
fi

section "7. invalid x-workspace rejected with 400"
CODE=$(curl -sS -o /dev/null -w "%{http_code}" --max-time 10 -X POST "$PROXY/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $KEY" \
    -H "x-workspace: /etc/probably-not-allowed" \
    -d '{"model":"composer-2.5","messages":[{"role":"user","content":"hi"}],"stream":false}')
if [[ "$CODE" == "400" ]]; then
    ok "/etc rejected with 400"
else
    bad "/etc x-workspace got $CODE, expected 400"
fi

echo
echo "─────────────────────────────"
echo "pass: $PASS   fail: $FAIL"
[[ "$FAIL" -eq 0 ]]
