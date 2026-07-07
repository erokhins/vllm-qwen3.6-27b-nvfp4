#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

PROMPT="Write 1000 text about kotlinx coroutines"
MAX_TOKENS="${MAX_TOKENS:-4096}"
RUNS="${RUNS:-3}"
if [ -n "${VALUES:-}" ]; then
  read -ra VALUES <<< "$VALUES"
else
  VALUES=(0 1 2 3 4 6 8)
fi
CONTAINER_NAME="qwen3.6-27b-nvfp4"
RESULTS_FILE="$DIR/spec_tokens_benchmark_results.csv"

echo "num_speculative_tokens,avg_tokens_per_sec" > "$RESULTS_FILE"

wait_for_health() {
  local timeout="$1"
  local waited=0
  while ! curl -s -m 3 -o /dev/null -w "%{http_code}" "http://localhost:8000/health" 2>/dev/null | grep -q 200; do
    sleep 5
    waited=$((waited + 5))
    if [ "$waited" -ge "$timeout" ]; then
      return 1
    fi
  done
  return 0
}

for N in "${VALUES[@]}"; do
  echo ""
  echo "=== num_speculative_tokens=$N ==="

  docker stop "$CONTAINER_NAME" >/dev/null 2>&1 || true
  sleep 2

  NUM_SPECULATIVE_TOKENS="$N" nohup ./serve.sh > "serve_spec_${N}.log" 2>&1 &

  echo "Waiting for server to become healthy..."
  if ! wait_for_health 360; then
    echo "ERROR: server did not become healthy within 360s for N=$N, skipping (see serve_spec_${N}.log)" >&2
    docker stop "$CONTAINER_NAME" >/dev/null 2>&1 || true
    continue
  fi

  echo "Server ready. Running $RUNS benchmark request(s)..."
  if AVG_TOKPS=$(python3 "$DIR/bench_request.py" --prompt "$PROMPT" --max-tokens "$MAX_TOKENS" --runs "$RUNS" --warmup 2>"bench_spec_${N}.log" | grep AVERAGE_TOKPS | cut -d= -f2) && [ -n "$AVG_TOKPS" ]; then
    cat "bench_spec_${N}.log"
  else
    echo "ERROR: benchmark request(s) failed for N=$N (see bench_spec_${N}.log), skipping" >&2
    docker stop "$CONTAINER_NAME" >/dev/null 2>&1 || true
    continue
  fi

  if [ "$N" -gt 0 ]; then
    ACCEPT_INFO=$(curl -s "http://localhost:8000/metrics" 2>/dev/null | grep -E "spec_decode_num_(drafts_total|accepted_tokens_total)\{" | awk -F'} ' '{print $2}' | paste -sd/ -)
    echo "N=$N -> avg tok/s = $AVG_TOKPS  (accepted/drafted tokens: $ACCEPT_INFO)"
  else
    echo "N=$N -> avg tok/s = $AVG_TOKPS  (baseline, no speculative decoding)"
  fi

  echo "$N,$AVG_TOKPS" >> "$RESULTS_FILE"

  docker stop "$CONTAINER_NAME" >/dev/null 2>&1 || true
  sleep 2
done

echo ""
echo "=== Summary ==="
column -t -s, "$RESULTS_FILE"
