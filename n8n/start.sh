#!/bin/bash
# Starts TripPolicy, n8n and a local test inbox. Everything listens on 127.0.0.1 only. Stop with Ctrl+C.
#   ./n8n/start.sh          offline test: sample flights and hotels, no API keys, no cost
#   ./n8n/start.sh --live   real AI and web search with the keys from .env (costs a little money)
set -euo pipefail
cd "$(dirname "$0")/.."

# n8n 2.35 needs Node 22.22 or newer. Use the nvm version if the default one is older.
for dir in "$HOME"/.nvm/versions/node/v22.*/bin; do [ -x "$dir/node" ] && PATH="$dir:$PATH"; done
export PATH

for port in 8000 5678 1025 1080; do
  if lsof -nP -iTCP:$port -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Port $port is already in use. Is it already running?"; exit 1
  fi
done

export N8N_USER_FOLDER="$PWD/n8n/.data" N8N_LISTEN_ADDRESS=127.0.0.1 N8N_HOST=localhost N8N_PORT=5678
export N8N_PROTOCOL=http N8N_SECURE_COOKIE=false WEBHOOK_URL=http://localhost:5678/ GENERIC_TIMEZONE=Europe/Berlin
# No usage data, update checks, templates or other calls to n8n's servers
export N8N_DIAGNOSTICS_ENABLED=false N8N_VERSION_NOTIFICATIONS_ENABLED=false N8N_TEMPLATES_ENABLED=false
export N8N_PERSONALIZATION_ENABLED=false N8N_HIRING_BANNER_ENABLED=false N8N_COMMUNITY_PACKAGES_ENABLED=false
export N8N_DYNAMIC_BANNERS_ENABLED=false N8N_LICENSE_AUTO_RENEW_ENABLED=false N8N_DISABLED_MODULES=mcp-registry
mkdir -p "$N8N_USER_FOLDER" n8n/logs
N8N=n8n/node_modules/.bin/n8n

# Load the workflow once. Later starts keep the changes you make in n8n.
if [ ! -f "$N8N_USER_FOLDER/.loaded" ]; then
  echo "First start: loading the workflow into n8n (takes a few minutes)..."
  {
    "$N8N" import:credentials --input=n8n/credentials/local-test-inbox.json
    "$N8N" import:workflow --input=n8n/workflows/trip-approval.json
    "$N8N" publish:workflow --id=tripPolicyApproval
  } >n8n/logs/setup.log 2>&1 || { echo "Loading failed. Look in n8n/logs/setup.log."; exit 1; }
  touch "$N8N_USER_FOLDER/.loaded"
fi

pids=()
stop() { trap - EXIT INT TERM; echo; echo "Stopping..."; kill "${pids[@]}" 2>/dev/null || true; wait 2>/dev/null || true; }
trap stop EXIT INT TERM

if [ "${1:-}" = "--live" ]; then
  .venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000 >n8n/logs/app.log 2>&1 & pids+=($!)
else
  .venv/bin/python -m n8n.offline_app >n8n/logs/app.log 2>&1 & pids+=($!)
fi
n8n/node_modules/.bin/maildev --ip 127.0.0.1 --smtp 1025 --web 1080 >n8n/logs/inbox.log 2>&1 & pids+=($!)
"$N8N" start >n8n/logs/n8n.log 2>&1 & pids+=($!)

wait_for() {
  for _ in $(seq 1 120); do
    curl -fs -o /dev/null "$2" && { echo "  ready: $1"; return; }
    sleep 1
  done
  echo "$1 did not start. Look in n8n/logs/."; exit 1
}
wait_for "TripPolicy" http://127.0.0.1:8000/health
wait_for "test inbox" http://127.0.0.1:1080/
wait_for "n8n" http://127.0.0.1:5678/healthz/readiness

cat <<'T'

  1. Trip form     http://localhost:5678/form/trip-request
  2. Test inbox    http://localhost:1080        (all emails land here, nothing is really sent)
  3. n8n editor    http://localhost:5678        (the first visit asks you to create a local account)
  4. TripPolicy    http://localhost:8000

  Press Ctrl+C to stop everything.
T
wait
