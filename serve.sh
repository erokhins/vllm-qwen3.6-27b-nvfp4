#!/usr/bin/env bash
set -euo pipefail

# Adapted for NVIDIA Spark (GB10, ARM64/aarch64, 128GB unified memory, compute cap 12.1)
# The GB10 is a Blackwell embedded SoC with unified memory — no separate VRAM ceiling.
# nvidia-smi reports memory as [N/A] since GPU and CPU share the 128GB pool.

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="nvidia/Qwen3.6-27B-NVFP4"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-115000}"
CONTAINER_NAME="qwen3.6-27b-nvfp4"
NUM_SPECULATIVE_TOKENS="${NUM_SPECULATIVE_TOKENS:-5}"
# Pinned, not "nightly": the nightly build has a known regression producing degenerate
# repeated-token output (e.g. "d d d d...") on consumer Blackwell (SM120, e.g. RTX 5090).
# See https://huggingface.co/nvidia/Qwen3.6-27B-NVFP4/discussions/4 — confirmed fixed in v0.24.0.
# v0.24.0 provides ARM64 (aarch64) image support for the Spark platform.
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
  # Prefill chunk size. On the GB10 with 128GB unified memory we have far more headroom
  # than the 32GB RTX 5090 the original script targeted. 8192 is safe here and avoids
  # the suboptimal-performance warning from vLLM.
  --max-num-batched-tokens 8192
  # On unified memory systems the GPU can use most of system RAM. 0.85 leaves ~19GB
  # for the host OS and container overhead, giving the model ~108GB to work with.
  # Tune down if the host runs other memory-heavy workloads.
  --gpu-memory-utilization 0.85
  --enable-auto-tool-choice
  --tool-call-parser qwen3_xml
  --override-generation-config '{"temperature": 0.6}'
  # Server-side default only — a request that explicitly sets chat_template_kwargs.enable_thinking
  # still overrides this.
  --default-chat-template-kwargs '{"enable_thinking": false}'
)

# vLLM disables prefix caching by default for hybrid-attention models like this one.
# Our real workload sends near-identical, huge, growing prompts turn after turn.
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
if [ "$ENABLE_PREFIX_CACHING" = "1" ]; then
  ARGS+=(--enable-prefix-caching)
fi

# Speculative decoding via MTP (Multi-Token Prediction).
# NUM_SPECULATIVE_TOKENS=0 disables speculative decoding entirely (baseline).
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