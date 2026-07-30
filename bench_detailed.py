#!/usr/bin/env python3
"""Detailed benchmark: measures prefill speed (prompt tok/s) and decode speed (generation tok/s)."""
import json
import sys
import time
import urllib.request

URL = "http://localhost:8000/v1/chat/completions"
MODEL = "nvidia/Qwen3.6-27B-NVFP4"


def bench(prompt, max_tokens, temperature=0.6, label=""):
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

    usage = out["usage"]
    prompt_tok = usage["prompt_tokens"]
    completion_tok = usage["completion_tokens"]
    total_time = t1 - t0

    # TTFT from the response (vLLM includes it in the response when available)
    ttft = out.get("metrics", {}).get("time_to_first_token_seconds")
    if ttft is not None:
        prefill_time = ttft
        decode_time = total_time - prefill_time
    else:
        # Estimate: prefill is roughly proportional to prompt tokens
        prefill_time = total_time * (prompt_tok / (prompt_tok + completion_tok))
        decode_time = total_time - prefill_time

    prefill_tokps = prompt_tok / prefill_time if prefill_time > 0 else 0
    decode_tokps = completion_tok / decode_time if decode_time > 0 else 0

    prefix = f"[{label}] " if label else ""
    print(f"{prefix}Prompt tokens:    {prompt_tok}")
    print(f"{prefix}Completion tokens: {completion_tok}")
    print(f"{prefix}Total time:       {total_time:.2f}s")
    print(f"{prefix}Prefill time:     {prefill_time:.2f}s  ({prefill_tokps:.0f} tok/s)")
    print(f"{prefix}Decode time:      {decode_time:.2f}s   ({decode_tokps:.0f} tok/s)")
    print(f"{prefix}Overall tok/s:    {(prompt_tok + completion_tok) / total_time:.1f}")
    print()
    return prefill_tokps, decode_tokps


def main():
    # Warmup
    print("=== Warmup ===")
    bench("Say OK.", 8, label="warmup")

    # Short prompt, long generation — isolates decode speed
    print("=== Decode benchmark (short prompt, 4096 tokens) ===")
    decode_tokps = []
    for i in range(3):
        _, d = bench(
            "Write 1000 words about kotlinx coroutines",
            4096,
            label=f"run {i}",
        )
        decode_tokps.append(d)

    avg_decode = sum(decode_tokps) / len(decode_tokps)
    print(f"Average decode speed: {avg_decode:.0f} tok/s")
    print()

    # Long prompt, short generation — isolates prefill speed
    print("=== Prefill benchmark (long prompt, 64 tokens) ===")
    long_prompt = "Explain the following code in detail. " + "Here is a line of code. " * 500
    prefill_tokps = []
    for i in range(3):
        p, _ = bench(
            long_prompt,
            64,
            label=f"run {i}",
        )
        prefill_tokps.append(p)

    avg_prefill = sum(prefill_tokps) / len(prefill_tokps)
    print(f"Average prefill speed: {avg_prefill:.0f} tok/s")
    print()

    # Mixed workload
    print("=== Mixed benchmark (medium prompt, 2048 tokens) ===")
    mixed_prompt = "Write a detailed technical essay about the following topics: " \
                   "kotlinx coroutines, structured concurrency, flow, channels, and suspend functions. " \
                   "Include code examples and best practices for each topic."
    mixed_decode = []
    for i in range(3):
        _, d = bench(mixed_prompt, 2048, label=f"run {i}")
        mixed_decode.append(d)

    avg_mixed = sum(mixed_decode) / len(mixed_decode)
    print(f"Average decode speed (mixed): {avg_mixed:.0f} tok/s")
    print()

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Prefill speed:     {avg_prefill:.0f} tok/s")
    print(f"  Decode speed:      {avg_decode:.0f} tok/s")
    print(f"  Decode (mixed):    {avg_mixed:.0f} tok/s")


if __name__ == "__main__":
    main()