#!/usr/bin/env bash
set -euo pipefail

# Adapted for NVIDIA Spark (GB10, ARM64/aarch64, 128GB unified memory, compute cap 12.1)
# The GB10 is a Blackwell embedded SoC with unified memory — no separate VRAM ceiling.
# nvidia-smi reports memory as [N/A] since GPU and CPU share the 128GB pool.

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# W4A4=1 serves the patched view of the checkpoint that runs the MLP layers with
# 4-bit activations as well as 4-bit weights, which nearly doubles prefill
# (939 -> 1870 tok/s at 10.4k context). Create it with ./make-w4a4-config.py, which
# also documents the accuracy caveat. W4A4=0 serves the checkpoint as shipped.
W4A4="${W4A4:-1}"
DEFAULT_MODEL="nvidia/Qwen3.6-27B-NVFP4"
if [ "$W4A4" = "1" ]; then
  if [ -f "$DIR/hf-cache/local-w4a4/config.json" ]; then
    DEFAULT_MODEL="/root/.cache/huggingface/local-w4a4"
  else
    echo "W4A4=1 but hf-cache/local-w4a4 is missing; run ./make-w4a4-config.py." >&2
    echo "Falling back to the stock W4A16 checkpoint." >&2
  fi
fi
MODEL="${MODEL:-$DEFAULT_MODEL}"
# Keep the API model id stable no matter where the weights are loaded from. Without
# this, W4A4=1 would rename the model to its on-disk path and every client that
# requests "nvidia/Qwen3.6-27B-NVFP4" would start getting 404s.
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-nvidia/Qwen3.6-27B-NVFP4}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-150000}"
CONTAINER_NAME="qwen3.6-27b-nvfp4"
NUM_SPECULATIVE_TOKENS="${NUM_SPECULATIVE_TOKENS:-5}"
# 16384 rather than 8192 so a ~10k-token prompt prefills in a single chunk instead of
# splitting into 8192 + remainder. Measured on the GB10 at 10.4k context: prefill went
# from 939 to 1077 tok/s (TTFT 11.09s -> 9.62s), decode unchanged. Raise further only
# if prompts routinely exceed this; the win comes from not straddling a chunk boundary.
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
# Kernel backend override, for experiments only; empty means vLLM's own auto-selection,
# which picks FlashInferCutlassNvFp4LinearKernel (a native FP4 GEMM) for the W4A4 layers
# on this GPU. Leave it empty: --linear-backend is global, and no single backend covers
# all three layer types in this checkpoint, so forcing one fails at startup with
#   "no '<backend>' kernel exists for this layer type"
# (flashinfer_b12x, for instance, has no counterpart for the FP8 attention layers).
LINEAR_BACKEND="${LINEAR_BACKEND:-}"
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
  --served-model-name "$SERVED_MODEL_NAME"
  --quantization modelopt
  --max-model-len "$MAX_MODEL_LEN"
  --reasoning-parser qwen3
  --max-num-seqs 4
  # Prefill chunk size. On the GB10 with 128GB unified memory we have far more headroom
  # than the 32GB RTX 5090 the original script targeted. 8192 is safe here and avoids
  # the suboptimal-performance warning from vLLM.
  # Raising this lets a long prompt prefill in fewer, larger GEMMs; changing it
  # invalidates the torch.compile cache, so the next start recompiles.
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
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

if [ -n "$LINEAR_BACKEND" ]; then
  ARGS+=(--linear-backend "$LINEAR_BACKEND")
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
