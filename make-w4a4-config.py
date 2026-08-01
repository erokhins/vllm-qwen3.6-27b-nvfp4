#!/usr/bin/env python3
"""Build a W4A4 view of the nvidia/Qwen3.6-27B-NVFP4 checkpoint.

The shipped checkpoint already contains everything needed to run the MLP layers
with 4-bit *activations* as well as 4-bit weights: every MLP projection has an
`input_scale` (a real calibrated activation scale) alongside `weight_scale` and
`weight_scale_2`. Only the metadata says otherwise -- each MLP entry in
`quantization_config.quantized_layers` declares `quant_algo: "W4A16_NVFP4"`,
which routes vLLM to `ModelOptNvFp4W4A16LinearMethod`. That class loads the
activation scale as an explicit placeholder and discards it, then pins the
Marlin weight-only kernel, so the GEMMs run in BF16.

Declaring those layers `NVFP4` instead routes them to
`ModelOptNvFp4LinearMethod`, which builds `input_global_scale_inv`, quantizes
activations to FP4 at each call and dispatches a real FP4 x FP4 tensor-core GEMM
(FlashInferCutlassNvFp4LinearKernel on GB10/SM121).

Measured on the GB10 at 10.4k context, 2000 generated tokens, 3 runs:

    stock W4A16, 8192 batched tokens    939 tok/s prefill   TTFT 11.09s
    stock W4A16, 16384 batched tokens  1077 tok/s prefill   TTFT  9.62s
    this W4A4,   16384 batched tokens  1870 tok/s prefill   TTFT  5.56s

Decode is unchanged (~24 tok/s) because decode is memory-bound -- the weights
were already 4-bit on the wire, so 4-bit arithmetic buys nothing there.

This writes a directory of symlinks plus one patched config.json, so it costs
~68K and leaves the original checkpoint byte-identical. `lm_head` is left as
W4A16 deliberately: it is the most accuracy-sensitive layer and contributes
almost nothing to prefill, since logits are computed for a single position.

Accuracy caveat: NVIDIA ships this as W4A16 and their own guidance calls W4A16
the recommended setting for low-concurrency interactive use, so this override is
not the vendor-validated path. Validation here was 8 prompts (quality_check.py)
against the stock config and found no regression, including needle retrieval at
12.6k tokens -- that is a smoke test, not an evaluation. Run a real benchmark
before trusting it for anything that matters.
"""
import json
import os
import sys

REPO = "models--nvidia--Qwen3.6-27B-NVFP4"
OUT_NAME = "local-w4a4"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    hub = os.path.join(here, "hf-cache", "hub", REPO)
    snapshots = os.path.join(hub, "snapshots")
    if not os.path.isdir(snapshots):
        sys.exit(f"no checkpoint at {snapshots}; run serve.sh once to download it")

    revs = sorted(os.listdir(snapshots))
    if len(revs) != 1:
        print(f"note: {len(revs)} revisions present, using {revs[-1]}", file=sys.stderr)
    rev = revs[-1]
    snap = os.path.join(snapshots, rev)

    out = os.path.join(here, "hf-cache", OUT_NAME)
    if os.path.exists(out):
        for f in os.listdir(out):
            os.unlink(os.path.join(out, f))
    else:
        os.makedirs(out)

    # Relative symlinks, so they resolve identically on the host and inside the
    # container where hf-cache is mounted at /root/.cache/huggingface.
    for name in sorted(os.listdir(snap)):
        if name == "config.json":
            continue
        os.symlink(os.path.join("..", "hub", REPO, "snapshots", rev, name),
                   os.path.join(out, name))

    cfg = json.load(open(os.path.join(snap, "config.json")))
    layers = cfg["quantization_config"]["quantized_layers"]
    patched = 0
    for name, info in layers.items():
        # Only the MLP projections: lm_head stays W4A16, and the 208 attention
        # projections are already FP8 W8A8, which is native on Blackwell.
        if info.get("quant_algo") == "W4A16_NVFP4" and ".mlp." in name:
            info["quant_algo"] = "NVFP4"
            patched += 1
    if not patched:
        sys.exit("patched nothing -- checkpoint layout changed, inspect config.json")
    # indent=4 and the trailing newline match the vendor's own formatting, so
    # diffing this file against the shipped config.json shows the 192 changed
    # quant_algo lines and nothing else. At indent=1 every line moved and the
    # diff was the whole file.
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=4)
        fh.write("\n")

    print(f"revision   {rev}")
    print(f"patched    {patched} MLP layers W4A16_NVFP4 -> NVFP4")
    print(f"wrote      {out}")
    print(f"serve with W4A4=1 ./serve.sh   (or MODEL=/root/.cache/huggingface/{OUT_NAME})")


if __name__ == "__main__":
    main()
