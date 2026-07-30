#!/usr/bin/env python3
"""Prefill/decode benchmark for the vLLM OpenAI-compatible endpoint.

Prefill speed is measured the way https://github.com/erokhins/model-bench does it:
stream the response over SSE and timestamp the first content delta. That timestamp
is time-to-first-token, which is the prompt-processing (prefill) wall clock, so

    prefill tok/s = prompt_tokens / ttft

Decode speed is measured only over the window *after* the first token, so prefill
cost does not leak into the generation rate.

Every request is always uncached. serve.sh passes --enable-prefix-caching, so
re-sending the same long prompt would hit the KV cache and report a fictitious
prefill speed (measured locally: 1755 tok/s cached against 1070 tok/s for a real
prefill of the same 4k context). Each prompt therefore opens with a unique
timestamp, which changes the very first block and so invalidates every downstream
prefix-cache block.

Note that TTFT is an upper bound on prefill time — it also includes queueing,
tokenization and the first decode step. At small context sizes that fixed overhead
dominates, so large-context numbers are the more honest measure of prefill throughput.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone

DEFAULT_URL = "http://localhost:8000/v1/chat/completions"
DEFAULT_MODEL = "nvidia/Qwen3.6-27B-NVFP4"

# Context sizes for the prefill sweep, in prompt tokens. Kept under serve.sh's
# MAX_MODEL_LEN default of 115000, with room for the generation.
DEFAULT_CONTEXT_SIZES = "1024,4096,16384,32768,65536"

FILLER = """
The following is a placeholder paragraph used to build up context length.
It contains natural-sounding but meaningless text designed to consume tokens
without triggering any particular pattern in the model.

Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod tempor
incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis
nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat.
Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore
eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt
in culpa qui officia deserunt mollit anim id est laborum.

Sed ut perspiciatis unde omnis iste natus error sit voluptatem accusantium
doloremque laudantium, totam rem aperiam, eaque ipsa quae ab illo inventore
veritatis et quasi architecto beatae vitae dicta sunt explicabo. Nemo enim
ipsam voluptatem quia voluptas sit aspernatur aut odit aut fugit, sed quia
consequuntur magni dolores eos qui ratione voluptatem sequi nesciunt.
"""


def unique_header():
    """A timestamp header that forces a real prefill.

    Prefix-cache block hashes are computed left to right, so making the first block
    unique invalidates every block after it. Microsecond precision would already be
    enough for sequential runs; the short uuid keeps it unique regardless.
    """
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")
    return (
        f"[UNIQUE TIMESTAMP: {ts} / {uuid.uuid4().hex[:8]}] "
        "This line makes the prompt unique so it cannot be served from the prefix cache.\n\n"
    )


def stream_request(url, model, prompt, max_tokens, temperature, ignore_eos=False):
    """Send one uncached streaming request, timing prefill and decode separately.

    Returns a dict with prefill_s/gen_s/total_s and the server's own token counts,
    or {"error": ...} on failure.
    """
    prompt = unique_header() + prompt

    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        # Ask vLLM for real token counts in a final chunk, so throughput is computed
        # from the server's tokenizer instead of a client-side estimate.
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if ignore_eos:
        # Generate exactly max_tokens instead of stopping at EOS, so the decode window
        # is a fixed size rather than however long the model felt like answering for.
        body["ignore_eos"] = True
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )

    first_tok = None
    last_tok = None
    text_len = 0
    usage = None
    start = time.perf_counter()

    try:
        with urllib.request.urlopen(req, timeout=3600) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue

                if chunk.get("usage"):
                    usage = chunk["usage"]

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                # With --reasoning-parser qwen3 the first deltas arrive as
                # reasoning_content whenever thinking is on; either one counts as
                # the model having started producing tokens.
                if delta.get("content") or delta.get("reasoning_content"):
                    now = time.perf_counter()
                    if first_tok is None:
                        first_tok = now
                    last_tok = now
                    text_len += len(delta.get("content") or "") + len(
                        delta.get("reasoning_content") or ""
                    )
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:200]}"}
    except Exception as e:  # noqa: BLE001 - report and keep the sweep going
        return {"error": str(e)}

    end = time.perf_counter()
    if first_tok is None:
        return {"error": "no content tokens received"}

    prompt_tokens = (usage or {}).get("prompt_tokens")
    completion_tokens = (usage or {}).get("completion_tokens")
    if not prompt_tokens:
        return {"error": "server did not report prompt_tokens (need stream usage)"}
    if not completion_tokens:
        # Rough fallback so a missing count degrades one metric instead of the run.
        completion_tokens = max(1, text_len // 4)

    return {
        "prefill_s": first_tok - start,
        # last_tok - first_tok spans the gaps between tokens, which is one fewer
        # interval than there are tokens; dividing by n would overstate decode speed.
        "gen_s": last_tok - first_tok,
        "gen_tokens": completion_tokens - 1,
        "total_s": end - start,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def calibrate_filler_tokens(url, model, temperature):
    """Measure tokens-per-FILLER-copy using the server's own tokenizer.

    Probes two sizes and takes the slope, which cancels out the constant per-request
    overhead (chat template plus the timestamp header) and avoids needing transformers
    installed just to size a prompt.
    """
    small, large = 2, 10
    a = stream_request(url, model, FILLER * small, 1, temperature)
    b = stream_request(url, model, FILLER * large, 1, temperature)
    for r in (a, b):
        if "error" in r:
            print(f"  calibration failed ({r['error']}), falling back to 4 chars/token",
                  file=sys.stderr)
            return len(FILLER) / 4
    per_copy = (b["prompt_tokens"] - a["prompt_tokens"]) / (large - small)
    print(f"  calibrated: {per_copy:.1f} tokens per filler block")
    return max(1.0, per_copy)


def build_context(target_tokens, tokens_per_copy):
    repeats = max(1, round(target_tokens / tokens_per_copy))
    return FILLER * repeats


def stats(values):
    if not values:
        return None
    s = sorted(values)

    def pct(p):
        return s[min(int(len(s) * p), len(s) - 1)]

    return {
        "count": len(s),
        "min": min(s),
        "mean": sum(s) / len(s),
        "median": pct(0.5),
        "p95": pct(0.95),
        "max": max(s),
    }


def print_table(title, rows):
    """rows: list of (label, stats-dict-or-None)."""
    print(title)
    print(f"  {'':<22}{'min':>10}{'mean':>10}{'median':>10}{'p95':>10}{'max':>10}")
    for label, st in rows:
        if st is None:
            print(f"  {label:<22}{'N/A':>10}{'N/A':>10}{'N/A':>10}{'N/A':>10}{'N/A':>10}")
        else:
            print(
                f"  {label:<22}{st['min']:>10.1f}{st['mean']:>10.1f}"
                f"{st['median']:>10.1f}{st['p95']:>10.1f}{st['max']:>10.1f}"
            )
    print()


def bench(args, tokens_per_copy):
    """Sweep context sizes, taking prefill and decode from the same request.

    One streamed request yields both metrics — TTFT is the prefill, everything after
    it is decode — so there is no need to benchmark them separately.
    """
    print("=== Benchmark ===")
    print(f"  {args.runs} run(s) per context size, generating up to "
          f"{args.gen_tokens} tokens, every request uncached")
    print()

    summary = []
    for target in args.context_sizes:
        context = build_context(target, tokens_per_copy)
        # The instruction goes after the filler so the model has something to answer;
        # only the leading timestamp needs to be unique.
        prompt = (f"{context}\n\nIgnore the text above. Write a detailed technical essay "
                  f"of about {args.gen_tokens // 2} words about kotlinx coroutines, "
                  "structured concurrency, flow, channels and suspend functions.")

        pre_tokps, ttfts, dec_tokps, actual = [], [], [], None
        for i in range(args.runs):
            r = stream_request(args.url, args.model, prompt, args.gen_tokens,
                               args.temperature, ignore_eos=not args.honor_eos)
            if "error" in r:
                print(f"  ~{target:>6} tok  run {i}: ERROR {r['error']}", file=sys.stderr)
                continue
            actual = r["prompt_tokens"]
            pre_rate = r["prompt_tokens"] / r["prefill_s"]
            pre_tokps.append(pre_rate)
            ttfts.append(r["prefill_s"])
            line = (f"  ~{target:>6} tok  run {i}: in={r['prompt_tokens']} "
                    f"out={r['completion_tokens']}  ttft={r['prefill_s']:.3f}s "
                    f"prefill={pre_rate:.0f} tok/s")
            if r["gen_s"] > 0 and r["gen_tokens"] > 0:
                dec_rate = r["gen_tokens"] / r["gen_s"]
                dec_tokps.append(dec_rate)
                line += f"  gen={r['gen_s']:.2f}s decode={dec_rate:.1f} tok/s"
            print(line)
        label = f"{actual or target} tok"
        summary.append((label, stats(pre_tokps), stats(ttfts), stats(dec_tokps)))
        print()

    print_table("Prefill throughput (tok/s) by context size:",
                [(l, s) for l, s, _, _ in summary])
    print_table("Prefill latency / TTFT (s) by context size:",
                [(l, s) for l, _, s, _ in summary])
    print_table("Decode throughput (tok/s) by context size:",
                [(l, s) for l, _, _, s in summary])
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--runs", type=int, default=3, help="runs per context size")
    ap.add_argument("--context-sizes", default=DEFAULT_CONTEXT_SIZES,
                    help=f"comma-separated prompt token targets (default {DEFAULT_CONTEXT_SIZES})")
    ap.add_argument("--gen-tokens", type=int, default=2000,
                    help="max_tokens to generate per request (default 2000)")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--honor-eos", action="store_true",
                    help="stop at EOS instead of always generating --gen-tokens; "
                         "output length then varies with whatever the model produces")
    args = ap.parse_args()

    args.context_sizes = [int(x) for x in args.context_sizes.split(",") if x.strip()]

    print("=== Warmup / calibration ===")
    w = stream_request(args.url, args.model, "Say OK.", 8, args.temperature)
    if "error" in w:
        print(f"endpoint not usable: {w['error']}", file=sys.stderr)
        return 1
    print(f"  warmup ok (ttft={w['prefill_s']:.3f}s)")
    tokens_per_copy = calibrate_filler_tokens(args.url, args.model, args.temperature)
    print()

    summary = bench(args, tokens_per_copy)

    print("=" * 62)
    print("SUMMARY")
    print("=" * 62)
    for label, pre, ttft, dec in summary:
        if pre:
            print(f"  {label:<12} prefill {pre['mean']:>7.0f} tok/s  "
                  f"(ttft median {ttft['median']:.3f}s)"
                  + (f"   decode {dec['mean']:>6.1f} tok/s" if dec else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
