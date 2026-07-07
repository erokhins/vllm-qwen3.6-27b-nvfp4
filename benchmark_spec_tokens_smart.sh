#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

PROMPT="Write 1000 text about kotlinx coroutines"
MAX_TOKENS="${MAX_TOKENS:-4096}"
RUNS="${RUNS:-3}"
TEMPERATURE="${TEMPERATURE:-0.6}"
START_N="${START_N:-6}"
START_STEP="${START_STEP:-4}"
MAX_N="${MAX_N:-60}"
CONTAINER_NAME="qwen3.6-27b-nvfp4"
RESULTS_FILE="$DIR/spec_tokens_smart_search_results.csv"

echo "num_speculative_tokens,avg_tokens_per_sec" > "$RESULTS_FILE"

declare -A RESULTS
LAST_TOKPS=""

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

gt() { awk "BEGIN{exit !($1 > $2)}"; }
ge() { awk "BEGIN{exit !($1 >= $2)}"; }

# test_n: starts the server for a given num_speculative_tokens, runs the benchmark,
# caches the result in RESULTS[N], and leaves it in $LAST_TOKPS.
# Run directly (not via command substitution) so RESULTS/LAST_TOKPS mutations are visible
# to the caller instead of being lost in a subshell.
test_n() {
  local N="$1"

  if [ -n "${RESULTS[$N]:-}" ]; then
    LAST_TOKPS="${RESULTS[$N]}"
    echo "N=$N -> avg tok/s = $LAST_TOKPS (cached)" >&2
    return 0
  fi

  echo "" >&2
  echo "=== num_speculative_tokens=$N ===" >&2

  docker stop "$CONTAINER_NAME" >/dev/null 2>&1 || true
  sleep 2

  NUM_SPECULATIVE_TOKENS="$N" nohup ./serve.sh > "serve_smart_${N}.log" 2>&1 &

  echo "Waiting for server to become healthy..." >&2
  if ! wait_for_health 360; then
    echo "ERROR: server did not become healthy within 360s for N=$N (see serve_smart_${N}.log)" >&2
    docker stop "$CONTAINER_NAME" >/dev/null 2>&1 || true
    RESULTS[$N]="0"
    LAST_TOKPS="0"
    echo "$N,0" >> "$RESULTS_FILE"
    return 1
  fi

  echo "Server ready. Running $RUNS benchmark request(s) at temperature=$TEMPERATURE..." >&2
  local AVG_TOKPS
  if AVG_TOKPS=$(python3 "$DIR/bench_request.py" --prompt "$PROMPT" --max-tokens "$MAX_TOKENS" --runs "$RUNS" --temperature "$TEMPERATURE" --warmup 2>"bench_smart_${N}.log" | grep AVERAGE_TOKPS | cut -d= -f2) && [ -n "$AVG_TOKPS" ]; then
    cat "bench_smart_${N}.log" >&2
  else
    echo "ERROR: benchmark request(s) failed for N=$N (see bench_smart_${N}.log)" >&2
    AVG_TOKPS="0"
  fi

  echo "N=$N -> avg tok/s = $AVG_TOKPS" >&2
  echo "$N,$AVG_TOKPS" >> "$RESULTS_FILE"

  docker stop "$CONTAINER_NAME" >/dev/null 2>&1 || true
  sleep 2

  RESULTS[$N]="$AVG_TOKPS"
  LAST_TOKPS="$AVG_TOKPS"
}

# --- Step 1: reconfirm the baseline point at the new temperature ---
test_n "$START_N"
BASE_N="$START_N"
BASE_TOKPS="$LAST_TOKPS"
echo "" >&2
echo "Baseline reconfirmed: N=$BASE_N -> $BASE_TOKPS tok/s (temperature=$TEMPERATURE)" >&2

# --- Step 2: increasing-step search while throughput keeps climbing ---
PREV_N="$BASE_N"
PREV_TOKPS="$BASE_TOKPS"
STEP="$START_STEP"
DECLINE_N=""
DECLINE_TOKPS=""

while :; do
  NEXT_N=$((PREV_N + STEP))
  if [ "$NEXT_N" -gt "$MAX_N" ]; then
    echo "" >&2
    echo "Reached MAX_N=$MAX_N while still climbing (N=$PREV_N -> $PREV_TOKPS tok/s); stopping search here." >&2
    DECLINE_N=""
    break
  fi

  test_n "$NEXT_N"
  NEXT_TOKPS="$LAST_TOKPS"
  echo "" >&2
  echo "Climb check: N=$NEXT_N -> $NEXT_TOKPS tok/s   (previous best: N=$PREV_N -> $PREV_TOKPS tok/s)" >&2

  if gt "$NEXT_TOKPS" "$PREV_TOKPS"; then
    PREV_N="$NEXT_N"
    PREV_TOKPS="$NEXT_TOKPS"
    STEP=$((STEP + 1))
  else
    DECLINE_N="$NEXT_N"
    DECLINE_TOKPS="$NEXT_TOKPS"
    break
  fi
done

BEST_N="$PREV_N"
BEST_TOKPS="$PREV_TOKPS"

# --- Step 3: binary search for the true peak between the last climbing point and the decline point ---
if [ -n "$DECLINE_N" ]; then
  LO_N="$PREV_N"; LO_TOKPS="$PREV_TOKPS"
  HI_N="$DECLINE_N"; HI_TOKPS="$DECLINE_TOKPS"

  echo "" >&2
  echo "Binary-searching the peak between N=$LO_N ($LO_TOKPS tok/s) and N=$HI_N ($HI_TOKPS tok/s)..." >&2

  while [ $((HI_N - LO_N)) -gt 1 ]; do
    MID_N=$(((LO_N + HI_N) / 2))
    test_n "$MID_N"
    MID_TOKPS="$LAST_TOKPS"
    echo "" >&2
    echo "Bisect: N=$MID_N -> $MID_TOKPS tok/s   (lo: N=$LO_N=$LO_TOKPS, hi: N=$HI_N=$HI_TOKPS)" >&2

    if ge "$MID_TOKPS" "$LO_TOKPS"; then
      LO_N="$MID_N"; LO_TOKPS="$MID_TOKPS"
    else
      HI_N="$MID_N"; HI_TOKPS="$MID_TOKPS"
    fi
  done

  if ge "$LO_TOKPS" "$HI_TOKPS"; then
    BEST_N="$LO_N"; BEST_TOKPS="$LO_TOKPS"
  else
    BEST_N="$HI_N"; BEST_TOKPS="$HI_TOKPS"
  fi
fi

echo "" >&2
echo "=== All tested points ===" >&2
sort -t, -k1 -n "$RESULTS_FILE" | column -t -s, >&2

echo ""
echo "=== Result ==="
echo "Optimal num_speculative_tokens = $BEST_N (avg $BEST_TOKPS tok/s at temperature=$TEMPERATURE)"
