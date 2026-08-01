#!/usr/bin/env bash
set -euo pipefail

# Adapted for NVIDIA Spark (GB10, ARM64/aarch64, 128GB unified memory, compute cap 12.1)
# The GB10 is a Blackwell embedded SoC with unified memory — no separate VRAM ceiling.
# nvidia-smi reports memory as [N/A] since GPU and CPU share the 128GB pool.

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# How the 192 MLP projections run. The 208 attention projections are FP8 W8A8 and
# lm_head is W4A16 in every case; only the MLPs change.
#   w4a4  4-bit weights, 4-bit activations, native FP4 GEMM. Nearly doubles prefill
#         over stock (939 -> 1870 tok/s at 10.4k). Build with ./make-w4a4-config.py.
#   fp8   requantized to FP8 W8A8, which doubles the MLP weight bytes. Measured
#         2012 tok/s prefill and 20.0 tok/s decode at 10.4k. Decode is down as
#         expected (memory-bound, twice the bytes); the prefill edge over w4a4's
#         recorded 1870 is NOT confirmed -- that number is from 2026-07-09 at a
#         different MAX_MODEL_LEN, with no same-day w4a4 re-run to compare against.
#         Build with ./make-fp8-mlp.py.
#   w4a16 the shipped algorithm, but served from a local directory like the two
#         above instead of by hub repo id. Same weights and same config bytes as
#         stock, so `w4a16` vs `stock` isolates the packaging and `w4a16` vs
#         `w4a4`/`fp8` isolates the algorithm. Build with ./make-w4a16-config.py.
#   stock the checkpoint as shipped, by hub repo id: 4-bit weights, BF16 math via Marlin.
# The two non-stock algorithms document their accuracy caveats in their build scripts.
MLP_QUANT="${MLP_QUANT:-w4a4}"
# Back-compat with the older boolean, which this flag replaces.
if [ "${W4A4:-}" = "0" ]; then MLP_QUANT="stock"; fi
DEFAULT_MODEL="nvidia/Qwen3.6-27B-NVFP4"
case "$MLP_QUANT" in
  stock) ;;
  w4a4|fp8|w4a16)
    case "$MLP_QUANT" in
      w4a4)  VIEW="local-w4a4";    BUILDER="./make-w4a4-config.py" ;;
      fp8)   VIEW="local-fp8-mlp"; BUILDER="./make-fp8-mlp.py" ;;
      w4a16) VIEW="local-w4a16";   BUILDER="./make-w4a16-config.py" ;;
    esac
    if [ -f "$DIR/hf-cache/$VIEW/config.json" ]; then
      DEFAULT_MODEL="/root/.cache/huggingface/$VIEW"
    else
      echo "MLP_QUANT=$MLP_QUANT but hf-cache/$VIEW is missing; run $BUILDER." >&2
      echo "Falling back to the stock W4A16 checkpoint." >&2
    fi
    ;;
  *)
    echo "unknown MLP_QUANT=$MLP_QUANT (want w4a4, fp8, w4a16 or stock)" >&2
    exit 1
    ;;
esac
MODEL="${MODEL:-$DEFAULT_MODEL}"
# Keep the API model id stable no matter where the weights are loaded from. Without
# this, any non-stock MLP_QUANT would rename the model to its on-disk path and every
# client that requests "nvidia/Qwen3.6-27B-NVFP4" would start getting 404s.
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-nvidia/Qwen3.6-27B-NVFP4}"
PORT="${PORT:-8000}"
# 250000 of the model's native 262144 max_position_embeddings, so no RoPE scaling is
# involved. Costs nothing until a request is actually that long: KV cache is allocated
# per block, and this only raises the ceiling on how many blocks one sequence may take.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-250000}"
CONTAINER_NAME="qwen3.6-27b-nvfp4"
NUM_SPECULATIVE_TOKENS="${NUM_SPECULATIVE_TOKENS:-5}"
# 16384 rather than 8192 so a ~10k-token prompt prefills in a single chunk instead of
# splitting into 8192 + remainder. Measured on the GB10 at 10.4k context: prefill went
# from 939 to 1077 tok/s (TTFT 11.09s -> 9.62s), decode unchanged. Raise further only
# if prompts routinely exceed this; the win comes from not straddling a chunk boundary.
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
# On unified memory the GPU allocates out of the same 128GB the host OS is using, so
# this is not a spare-VRAM knob -- whatever vLLM reserves, the host cannot have. 0.85
# was too aggressive: it left the box with 3.3GB available and 5.1GB pushed to swap.
#
# Sizing, measured at 0.85 on the 121.7GiB the kernel reports:
#   KV cache      41.8 KiB/token (64 layers, fp8_e4m3 KV)
#   non-KV        26.9 GiB (20.8 weights + ~6.1 activations and cudagraphs)
#   KV allocated  76.6 GiB = 1.92M tokens
# 1.92M tokens is ~7.7 full-length sequences when --max-num-seqs is 4, so most of that
# was never reachable. At 0.70 the KV cache is 58.3 GiB = 1.46M tokens = 5.9 sequences
# of 250k, still comfortably above the 1.00M-token worst case, and hands ~18GB back to
# the host. Spare KV is not wasted -- prefix caching uses it -- but not at the cost of
# swapping the desktop out.
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.70}"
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
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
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
