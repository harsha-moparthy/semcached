#!/usr/bin/env bash
# Full evaluation pipeline: traffic -> sweep -> live replay -> plots.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== 1/4 building traffic from QQP =="
uv run python replay/build_traffic.py

echo "== 2/4 offline threshold sweep =="
uv run python replay/sweep.py

echo "== 3/4 live replay through the proxy =="
SEMCACHED_MOCK_DELAY_MS=120 uv run uvicorn mock_upstream.server:app --port 9200 --log-level warning &
MOCK_PID=$!
SEMCACHED_THRESHOLD="${SEMCACHED_THRESHOLD:-0.92}" SEMCACHED_MAX_TEMP=0.3 \
  uv run uvicorn semcached.proxy:app --port 9100 --log-level warning &
PROXY_PID=$!
trap 'kill $MOCK_PID $PROXY_PID 2>/dev/null || true' EXIT
for i in $(seq 1 60); do
  curl -s -o /dev/null http://127.0.0.1:9100/admin/stats && break
  sleep 1
done
uv run python replay/run_live.py

echo "== 4/4 plotting =="
uv run python replay/plot.py
echo "done. see results/"
