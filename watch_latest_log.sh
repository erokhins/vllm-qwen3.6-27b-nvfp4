#!/usr/bin/env bash
# Continuously follows whichever *.log file was modified most recently, switching
# automatically when a newer log file shows up (e.g. serve_spec_0.log -> serve_spec_1.log).
# Behaves like a single ongoing `tail -f`: only the first file dumps trailing context,
# every later switch starts clean so restarted servers don't re-dump their startup output.
set -euo pipefail

dir="${1:-$(dirname "$0")}"
pattern="${2:-*.log}"

current=""
tail_pid=""

cleanup() {
    [[ -n "$tail_pid" ]] && kill "$tail_pid" 2>/dev/null
}
trap cleanup EXIT

while true; do
    latest=$(ls -t "$dir"/$pattern 2>/dev/null | head -1)
    if [[ -n "$latest" && "$latest" != "$current" ]]; then
        [[ -n "$tail_pid" ]] && kill "$tail_pid" 2>/dev/null
        echo "=== watching: $latest ==="
        if [[ -z "$current" ]]; then
            tail -n 20 -f "$latest" &   # first file: show a bit of trailing context
        else
            tail -n 0 -f "$latest" &    # switching files: only new lines, no re-dump
        fi
        tail_pid=$!
        current="$latest"
    fi
    sleep 2
done
