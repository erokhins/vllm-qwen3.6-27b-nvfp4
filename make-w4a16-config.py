#!/usr/bin/env python3
"""Build a stock-algorithm (W4A16) view of the nvidia/Qwen3.6-27B-NVFP4 checkpoint.

This one changes nothing about the model. It exists so the shipped algorithm can
be served through the same plumbing as the two experimental views -- a local
directory under hf-cache, reached by path rather than by hub repo id -- which
takes packaging out of the comparison when A/B-ing them:

    hf-cache/local-w4a16     MLPs W4A16_NVFP4, weights via symlink   (this script)
    hf-cache/local-w4a4      MLPs NVFP4, weights via symlink         (make-w4a4-config.py)
    hf-cache/local-fp8-mlp   MLPs FP8, weights rewritten             (make-fp8-mlp.py)

config.json is copied byte for byte rather than re-serialized, so this view is
indistinguishable from the shipped checkpoint on content -- only its path
differs. MLP_QUANT=stock serves the same algorithm straight from the hub repo
id, so `stock` vs `w4a16` isolates packaging, and `w4a16` vs `w4a4`/`fp8`
isolates the algorithm.

Costs ~68K: everything except config.json is a relative symlink.
"""
import json
import os
import shutil
import sys

REPO = "models--nvidia--Qwen3.6-27B-NVFP4"
OUT_NAME = "local-w4a16"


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

    # Guard against silently serving something that is not the stock algorithm,
    # e.g. if a future checkpoint ships its MLPs already declared differently.
    cfg = json.load(open(os.path.join(snap, "config.json")))
    layers = cfg["quantization_config"]["quantized_layers"]
    mlp = {n: i.get("quant_algo") for n, i in layers.items() if ".mlp." in n}
    unexpected = {a for a in mlp.values() if a != "W4A16_NVFP4"}
    if not mlp or unexpected:
        sys.exit(f"expected every MLP layer to be W4A16_NVFP4, found {unexpected or 'none'}"
                 " -- checkpoint layout changed, inspect config.json")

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
    # A real copy, not a symlink: editing it must not touch the original checkpoint.
    shutil.copyfile(os.path.join(snap, "config.json"), os.path.join(out, "config.json"))

    print(f"revision   {rev}")
    print(f"unchanged  {len(mlp)} MLP layers stay W4A16_NVFP4")
    print(f"wrote      {out}")
    print(f"serve with MLP_QUANT=w4a16 ./serve.sh")


if __name__ == "__main__":
    main()
