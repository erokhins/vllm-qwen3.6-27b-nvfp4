#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="nvidia/Qwen3.6-27B-NVFP4"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-115000}"
CONTAINER_NAME="qwen3.6-27b-nvfp4"
NUM_SPECULATIVE_TOKENS="${NUM_SPECULATIVE_TOKENS:-5}"
# Pinned, not "nightly": the nightly build has a known regression producing degenerate
# repeated-token output (e.g. "d d d d...") on consumer Blackwell (SM120, e.g. RTX 5090).
# See https://huggingface.co/nvidia/Qwen3.6-27B-NVFP4/discussions/4 — confirmed fixed in v0.24.0.
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:v0.24.0}"

if [ -f "$DIR/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "$DIR/.env"
  set +a
fi

mkdir -p "$DIR/hf-cache" "$DIR/vllm-cache" "$DIR/triton-cache"

ARGS=(
  "$MODEL"
  --quantization modelopt
  --max-model-len "$MAX_MODEL_LEN"
  --reasoning-parser qwen3
  --max-num-seqs 4
  # Prefill chunk size. 8192 OOM-crashed the whole engine (not just the request) on a real
  # ~20k-token agent prompt: chunk size directly sets the size of per-layer activation buffers
  # during prefill, and we're already near the 32GB VRAM ceiling. 2048 (vLLM's own suboptimal-
  # performance-warning default) is proven safe; 4096 is a still-conservative middle ground,
  # verified against the same prompt that crashed at 8192 (see README).
  --max-num-batched-tokens 4096
  --gpu-memory-utilization 0.92
  --enable-auto-tool-choice
  --tool-call-parser qwen3_xml
  --override-generation-config '{"temperature": 0.6}'
  # Server-side default only — a request that explicitly sets chat_template_kwargs.enable_thinking
  # still overrides this. This is the last thing the chat template renders, after all prior
  # conversation content, so it doesn't disturb the cached prefix from prefix caching above.
  --default-chat-template-kwargs '{"enable_thinking": false}'
)

# vLLM disables prefix caching by default for hybrid-attention models like this one ("still
# experimental" per its own source). Our real workload sends near-identical, huge, growing
# prompts turn after turn (agent-style tool use) — without this, every turn re-prefills the
# entire conversation from scratch regardless of how little is new. Toggle off with
# ENABLE_PREFIX_CACHING=0 if it causes incorrect output or instability (that's the actual risk
# being tested, not just a performance flag).
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
if [ "$ENABLE_PREFIX_CACHING" = "1" ]; then
  ARGS+=(--enable-prefix-caching)
fi

# Workload is strictly sequential single (often very long) requests, never concurrent —
# so max-num-seqs is kept minimal (freeing Mamba-cache-block and cudagraph memory that would
# otherwise be reserved for concurrency we never use) and that memory goes toward a much
# larger max-model-len instead. See the OOM incident note further down for max-num-batched-tokens.
#
# NUM_SPECULATIVE_TOKENS=0 disables speculative decoding entirely (baseline).
# A single-stream verify step processes (num_speculative_tokens + 1) tokens, so the
# CUDA-graph capture sizes must include that exact size or it falls back to the slow
# non-graph path for every verify step (this silently tanked N=8 under a fixed cap of 8
# back when max-num-seqs was 64; the base list is now capped to max-num-seqs itself).
CAPTURE_SIZES=(1 2 4)
if [ "$NUM_SPECULATIVE_TOKENS" -gt 0 ]; then
  VERIFY_SIZE=$((NUM_SPECULATIVE_TOKENS + 1))
  if [ "$VERIFY_SIZE" -gt 4 ]; then
    CAPTURE_SIZES+=("$VERIFY_SIZE")
  fi
  ARGS+=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": $NUM_SPECULATIVE_TOKENS}")
fi
ARGS+=(--cudagraph-capture-sizes "${CAPTURE_SIZES[@]}")

docker run --rm --gpus all \
  --name "$CONTAINER_NAME" \
  --ipc=host \
  -p "${PORT}:8000" \
  -v "$DIR/hf-cache:/root/.cache/huggingface" \
  -v "$DIR/vllm-cache:/root/.cache/vllm" \
  -v "$DIR/triton-cache:/root/.triton" \
  -e "HF_TOKEN=${HUGGING_FACE:-}" \
  "$VLLM_IMAGE" \
  "${ARGS[@]}"
