#!/usr/bin/env python3
import argparse
import json
import sys
import time
import urllib.request

URL = "http://localhost:8000/v1/chat/completions"
MODEL = "nvidia/Qwen3.6-27B-NVFP4"


def chat(prompt, max_tokens, temperature=0):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        out = json.loads(resp.read())
    t1 = time.perf_counter()
    return out, t1 - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--warmup", action="store_true")
    args = ap.parse_args()

    if args.warmup:
        chat("Say OK.", 8, temperature=args.temperature)

    tokps = []
    for i in range(args.runs):
        out, dt = chat(args.prompt, args.max_tokens, temperature=args.temperature)
        usage = out["usage"]
        finish = out["choices"][0]["finish_reason"]
        tps = usage["completion_tokens"] / dt
        tokps.append(tps)
        print(
            f"  run {i}: completion_tokens={usage['completion_tokens']} time={dt:.2f}s "
            f"tok/s={tps:.1f} finish_reason={finish}",
            file=sys.stderr,
        )

    avg = sum(tokps) / len(tokps)
    print(f"AVERAGE_TOKPS={avg:.2f}")


if __name__ == "__main__":
    main()
