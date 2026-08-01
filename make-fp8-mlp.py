#!/usr/bin/env python3
"""Build an FP8 (W8A8) view of the MLP layers of nvidia/Qwen3.6-27B-NVFP4.

Unlike make-w4a4-config.py, this one cannot be a config edit. That script only
changed a label -- the FP4 weights on disk were already what
`ModelOptNvFp4LinearMethod` wanted, so declaring the MLP layers `NVFP4` was
enough. FP8 is a different tensor layout, so the weights have to be rebuilt:

    on disk (NVFP4)                         what ModelOptFp8LinearMethod wants
    weight         U8      [out, in/2]      weight       F8_E4M3 [out, in]
    weight_scale   F8_E4M3 [out, in/16]     weight_scale F32     []  (per tensor)
    weight_scale_2 F32     []               input_scale  F32     []  (static)
    input_scale    F32     []

So this script dequantizes each MLP projection from FP4 to fp32 and requantizes
it to FP8 E4M3 with one per-tensor scale, then rewrites the safetensors shards.
That costs ~8.5GB of extra disk (the 192 MLP projections hold 17.1B of the
model's 27B parameters, and they go from 0.5 to 1.0 bytes per parameter).

Scale conventions, which the two formats do not share:

  * weight_scale (FP8) = amax(|W|)/448, measured on the dequantized weights.
    Nothing is carried over from the FP4 scales; they are per-16-element blocks
    and FP8 here is per tensor.
  * input_scale (FP8) = amax(x)/448, and the NVFP4 input_scale on disk is
    amax(x)/(6*448) -- vLLM's ref_nvfp4_quant computes
    `scale = (1/input_scale) * vec_max/6` and clamps it at 448, which saturates
    exactly when vec_max == amax. So the FP8 scale is the FP4 one times 6.
    Verified on layer 0: 0.0016276 * 2688 = 4.375 = amax.

  The activation scales are therefore the vendor's own calibrated amax values,
  not a recalibration -- only the divisor changes.

What is left alone: the 208 attention projections (already FP8 W8A8, native on
Blackwell), lm_head (W4A16, most accuracy-sensitive and irrelevant to prefill),
the mtp module (unquantized), and all norms/conv1d.

Measured on the GB10, 3 runs, 2000 generated tokens, MAX_MODEL_LEN=150000:

    10437 tok context   2012 tok/s prefill   TTFT 5.16s   decode 20.0 tok/s
    32863 tok context   1185 tok/s prefill   TTFT 27.7s   decode 19.2 tok/s

Decode fell as predicted -- it is memory-bound and this doubles the MLP weight
bytes, so ~24 tok/s became 20.0. Prefill did not: 2012 tok/s beats the 1870
recorded for W4A4, which is the opposite of what halving the tensor-core rate
should do. Do not trust that gap yet. The 1870 was measured on 2026-07-09 at
MAX_MODEL_LEN=115000 and there is no same-day W4A4 re-run to compare against;
a like-for-like A/B is still owed.

The reason to try FP8 at all is accuracy: per-tensor FP8 E4M3 carries 3 mantissa
bits against FP4 E2M1's 1, so it should be the more faithful of the two, and W4A4
is explicitly not the vendor-validated path. That has not been checked here --
quality_check.py has not been run against this view.

Needs torch + safetensors, so run it inside the serving image, with the server
stopped (it holds ~108GB of the 128GB pool):

    docker run --rm --gpus all --entrypoint python3 -v "$PWD:/work" -w /work \
      vllm/vllm-openai:v0.24.0 make-fp8-mlp.py

Then serve it with MLP_QUANT=fp8 ./serve.sh
"""
import argparse
import json
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

REPO = "models--nvidia--Qwen3.6-27B-NVFP4"
OUT_NAME = "local-fp8-mlp"

FP8_MAX = 448.0
FP4_MAX = 6.0
# NVFP4 packs 16 values per block scale. Read from the config rather than assumed;
# this is only the fallback.
DEFAULT_BLOCK = 16
# E2M1 magnitudes, indexed by the low 3 bits of each nibble.
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
# Rows of a weight matrix to unpack at once. Bounds the int64 gather used for the
# E2M1 lookup, which is 8x the size of the nibbles it indexes.
ROW_SLAB = 2048


def dequantize_nvfp4(packed, block_scale, global_scale, block, lut, out):
    """FP4 -> fp32, into the preallocated `out` [rows, cols].

    packed is U8 [rows, cols/2] holding two E2M1 values per byte, low nibble
    first; block_scale is F8_E4M3 [rows, cols/block]; global_scale is a scalar.
    Mirrors vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils
    (break_fp4_bytes + dequantize_to_dtype with swizzle=False).
    """
    rows = packed.shape[0]
    scales = block_scale.to(torch.float32) * global_scale
    for i in range(0, rows, ROW_SLAB):
        j = min(i + ROW_SLAB, rows)
        chunk = packed[i:j]
        nibbles = torch.stack((chunk & 0x0F, chunk >> 4), dim=-1).flatten(-2)
        vals = lut[(nibbles & 0x07).long()]
        vals = torch.where((nibbles & 0x08).bool(), -vals, vals)
        out[i:j] = vals.view(j - i, -1, block).mul_(scales[i:j].unsqueeze(-1)).view(j - i, -1)
    return out


def requantize_to_fp8(weight_f32):
    """fp32 -> (F8_E4M3 weight, F32 per-tensor scale), ModelOpt static convention."""
    amax = weight_f32.abs().amax()
    # A zero tensor would give a zero scale and NaNs downstream; ModelOpt writes 1.0.
    scale = (amax / FP8_MAX) if amax > 0 else torch.ones_like(amax)
    q = (weight_f32 / scale).clamp_(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q, scale.to(torch.float32).cpu()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="where to run the dequant/requant math (default: %(default)s)")
    ap.add_argument("--out", default=OUT_NAME, help="output dir under hf-cache/")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    snapshots = os.path.join(here, "hf-cache", "hub", REPO, "snapshots")
    if not os.path.isdir(snapshots):
        sys.exit(f"no checkpoint at {snapshots}; run serve.sh once to download it")

    revs = sorted(os.listdir(snapshots))
    if len(revs) != 1:
        print(f"note: {len(revs)} revisions present, using {revs[-1]}", file=sys.stderr)
    rev = revs[-1]
    snap = os.path.join(snapshots, rev)

    out = os.path.join(here, "hf-cache", args.out)
    if os.path.exists(out):
        for f in os.listdir(out):
            os.unlink(os.path.join(out, f))
    else:
        os.makedirs(out)

    cfg = json.load(open(os.path.join(snap, "config.json")))
    layers = cfg["quantization_config"]["quantized_layers"]
    targets = {n for n, i in layers.items()
               if i.get("quant_algo") == "W4A16_NVFP4" and ".mlp." in n}
    if not targets:
        sys.exit("found no W4A16_NVFP4 MLP layers -- checkpoint layout changed")
    block = layers[sorted(targets)[0]].get("group_size", DEFAULT_BLOCK)

    index_path = os.path.join(snap, "model.safetensors.index.json")
    weight_map = json.load(open(index_path))["weight_map"]
    shards = sorted(set(weight_map.values()))

    device = torch.device(args.device)
    lut = torch.tensor(E2M1, dtype=torch.float32, device=device)
    print(f"revision   {rev}")
    print(f"targets    {len(targets)} MLP projections, group_size {block}, device {device}")

    new_map = {}
    total_bytes = 0
    errors = []
    for shard in shards:
        keys = sorted(k for k, v in weight_map.items() if v == shard)
        tensors = {}
        with safe_open(os.path.join(snap, shard), framework="pt") as f:
            for key in keys:
                base, _, suffix = key.rpartition(".")
                if base in targets:
                    # Rebuilt from the group below; weight_scale_2 disappears and
                    # weight_scale changes meaning, so only act on the weight.
                    if suffix != "weight":
                        if suffix == "input_scale":
                            # amax/(6*448) -> amax/448
                            tensors[key] = (f.get_tensor(key).to(torch.float32)
                                            * FP4_MAX).cpu()
                        continue
                    packed = f.get_tensor(key).to(device)
                    bscale = f.get_tensor(base + ".weight_scale").to(device)
                    gscale = f.get_tensor(base + ".weight_scale_2").to(device).to(torch.float32)
                    rows, cols = packed.shape[0], packed.shape[1] * 2
                    buf = torch.empty((rows, cols), dtype=torch.float32, device=device)
                    deq = dequantize_nvfp4(packed, bscale, gscale, block, lut, buf)
                    q, scale = requantize_to_fp8(deq)
                    # Fidelity of the requantization itself, against the FP4 values
                    # it is approximating -- not an accuracy claim about either format.
                    denom = deq.abs().amax().clamp_min(1e-12)
                    errors.append(((q.to(torch.float32) * scale.to(device) - deq)
                                   .abs().amax() / denom).item())
                    tensors[key] = q.cpu()
                    tensors[base + ".weight_scale"] = scale
                    del packed, bscale, deq, buf, q
                else:
                    tensors[key] = f.get_tensor(key)

        save_file(tensors, os.path.join(out, shard), metadata={"format": "pt"})
        size = os.path.getsize(os.path.join(out, shard))
        total_bytes += size
        for k in tensors:
            new_map[k] = shard
        print(f"  {shard}  {len(tensors)} tensors  {size / 1e9:.2f}GB")
        del tensors
        if device.type == "cuda":
            torch.cuda.empty_cache()

    json.dump({"metadata": {"total_size": total_bytes}, "weight_map": new_map},
              open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=1)

    for name, info in layers.items():
        if name in targets:
            info.pop("group_size", None)
            info["quant_algo"] = "FP8"
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)

    # Everything else (tokenizer, chat template, preprocessor config) is unchanged;
    # relative symlinks resolve both on the host and under /root/.cache/huggingface.
    skip = {"config.json", "model.safetensors.index.json"}
    for name in sorted(os.listdir(snap)):
        if name in skip or name.endswith(".safetensors"):
            continue
        os.symlink(os.path.join("..", "hub", REPO, "snapshots", rev, name),
                   os.path.join(out, name))

    worst = max(errors) if errors else 0.0
    print(f"requantized {len(errors)} projections W4A16_NVFP4 -> FP8")
    print(f"max requant deviation from the FP4 values: {worst * 100:.2f}% of tensor amax")
    print(f"wrote      {out}  ({total_bytes / 1e9:.1f}GB)")
    print(f"serve with MLP_QUANT=fp8 ./serve.sh")


if __name__ == "__main__":
    main()
