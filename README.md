# Qwen3.6-27B-NVFP4 — local OpenAI-compatible server

Serves [`nvidia/Qwen3.6-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-27B-NVFP4) (27B dense,
hybrid Gated-DeltaNet/Gated-Attention, NVFP4-quantized) via vLLM's OpenAI-compatible API, on a
single RTX 5090 (32GB VRAM).

## Requirements

- NVIDIA driver matching the installed kernel module (check with `nvidia-smi`)
- Docker with the NVIDIA Container Toolkit (`docker run --gpus all ubuntu nvidia-smi` should work)
- `.env` file in this directory with `HUGGING_FACE=hf_...` (a token isn't required — the repo
  isn't gated — but it's wired in anyway)

## Usage

```bash
./serve.sh                # starts the server on :8000 (foreground)
```

First run downloads ~20GB of weights into `./hf-cache/` (persists across restarts) plus the
`vllm/vllm-openai:v0.24.0` image. Subsequent starts skip the download.

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"nvidia/Qwen3.6-27B-NVFP4","messages":[{"role":"user","content":"hi"}],"max_tokens":300}'
```

Manage the container:
```bash
docker stop qwen3.6-27b-nvfp4
docker logs -f qwen3.6-27b-nvfp4
```

Override defaults via env vars: `PORT`, `MAX_MODEL_LEN` (default `120000`),
`ENABLE_PREFIX_CACHING` (default `1`, see below — set to `0` to disable if it ever misbehaves).

### Note: tuned for sequential single-request workloads, not concurrency

`--max-num-seqs 4` and the CUDA-graph capture sizes are deliberately minimal — this deployment is
tuned for one (possibly very long) request at a time, not concurrent traffic. That's what makes
`128000`-token context affordable in the first place: skipping concurrency headroom frees the
memory that would otherwise sit idle, and puts it into a longer per-request context instead. If
your workload changes to genuinely concurrent requests, `max-num-seqs` and `max-model-len` will
need to be re-balanced against each other (see the OOM section below for how tight this budget is).

### Note: this is a reasoning model

Responses include a `reasoning` field (chain-of-thought) separate from `content`. Set
`max_tokens` to at least ~500-1000 for non-trivial prompts, or the response may hit the token
limit mid-thought before producing a final answer.

## Why the flags in `serve.sh` are set the way they are

NVIDIA's model card recommends:
```
vllm serve nvidia/Qwen3.6-27B-NVFP4 --port 8000 --quantization modelopt --max-model-len 262144 --reasoning-parser qwen3
```
That OOMs on a single 32GB consumer card: the 20GB of weights plus vLLM's default CUDA-graph
capture (compiling graphs for dozens of batch sizes ahead of time) pushed VRAM usage to ~29GB
before the KV cache was even allocated, leaving no room for it.

Fixes applied in `serve.sh`:
- `--cudagraph-capture-sizes` (computed dynamically) — the default captures CUDA graphs for ~53
  batch sizes up to 512, which is what actually caused the OOM (each captured graph reserves its
  own memory). We only care about small concurrency on a single card, so `serve.sh` captures just
  `[1, 2, 4, 8]` — cutting that overhead to a fraction of a GB while still getting the full
  graph-replay speedup for those sizes. (An earlier attempt used `--enforce-eager` to disable
  graphs entirely, which avoided the OOM too but cost ~3.6x single-stream throughput — see
  Performance below.) With speculative decoding on, `serve.sh` also adds
  `num_speculative_tokens + 1` to this list whenever it exceeds 8 — a single-stream verify step
  processes that many tokens per forward pass, and if that exact size isn't captured, every verify
  step silently falls back to the slow non-graph path. This bit us once (see below) before the fix.
- `--max-num-seqs 64` — required alongside the above. This architecture keeps a fixed-size Mamba
  cache "block" per concurrent decode sequence (for the Gated-DeltaNet linear-attention state).
  vLLM validates that the default `max_num_seqs` (256) doesn't exceed how many such blocks fit in
  memory (came out to 118 here) before it'll allow CUDA graph capture; 64 is a safe, still-generous
  margin under that.
- `--max-model-len 32768` — down from the native 262144, to keep KV cache reservation modest.
  Raise this (`MAX_MODEL_LEN=131072 ./serve.sh`) if you need longer context; it trades against
  the KV cache size shown at startup ("GPU KV cache size: N tokens").
- `--gpu-memory-utilization 0.9` — the default; 0.95 was tried first and failed because some
  VRAM is already used by the desktop session.
- `--enable-auto-tool-choice --tool-call-parser qwen3_xml` — required for `tool_choice: "auto"`
  requests; without it vLLM rejects them with a 400. `qwen3_xml` matches this model's chat
  template, which emits tool calls as `<tool_call><function=...><parameter=...>` XML rather than
  raw JSON.
- `--override-generation-config '{"temperature": 0.6}'` — changes the *server-side default*
  temperature used when a request omits it (the checkpoint's own `generation_config.json` ships
  `temperature: 1.0`). Requests that set `temperature` explicitly are unaffected either way —
  this only matters for clients that don't specify it.

- `--speculative-config '{"method": "qwen3_5_mtp", "num_speculative_tokens": 5}'` — enables
  speculative decoding using the model's own built-in MTP (multi-token-prediction) head as the
  draft model. The checkpoint ships `mtp_num_hidden_layers: 1` in `config.json` — an extra
  lightweight layer (same mechanism as DeepSeek-V3's MTP module) trained to guess the next token
  ahead, bundled in the same weights already on disk. No separate draft model or download needed;
  vLLM auto-shares the embedding/lm_head weights between target and drafter. `num_speculative_tokens=5`
  is the result of a search (see Tuning section below) — override per-run with
  `NUM_SPECULATIVE_TOKENS=<n> ./serve.sh` (`0` disables speculative decoding entirely).

Also worth knowing: the model falls back to the **Marlin weight-only kernel** for FP4 compute
(`Your GPU does not have native support for FP4 computation`). NVIDIA's native NVFP4 tensor-core
GEMM path currently targets datacenter Blackwell (B100/B200); consumer Blackwell (RTX 50-series)
dequantizes weights on the fly instead. Memory savings are unaffected; compute throughput is
lower than it would be on datacenter hardware.

## Pinned vLLM image (nightly has a degenerate-output bug)

`serve.sh` uses `vllm/vllm-openai:v0.24.0`, **not** `:nightly`. The nightly build we started with
(`0.23.1rc1.dev799+g69715823d`) has a regression that makes this model occasionally collapse into
repeated-token garbage — e.g. `"d d d d d d..."` or a verbatim-repeated sentence looped forever —
confirmed by multiple independent reports on
[the model's HF discussions](https://huggingface.co/nvidia/Qwen3.6-27B-NVFP4/discussions/4),
all specific to **consumer Blackwell (SM120, e.g. RTX 5090)** and all confirming it's fixed in the
`v0.24.0` stable release. This was originally caught while benchmarking with a long-form writing
prompt (`"Write 1000 text about kotlinx coroutines"`): at `temperature=0` the model would fall
into the loop and never emit an EOS token, generating indefinitely (tested to 16k+ tokens without
stopping); at `temperature=0.6` it would randomly stumble in and out of the loop, producing wildly
inconsistent completion lengths from run to run. Neither `repetition_penalty` nor
`presence_penalty`/`frequency_penalty` fixed it — they just shifted the degeneration into a
different pathological pattern (word-fragment or synonym-chain loops instead of exact repeats).
Switching the image tag to `v0.24.0` resolved it outright: 7 repeat tests (2 at temp=0, 5 at
temp=0.6, same prompt) all now produce coherent output with a clean `finish_reason: stop`.

The "Adaptive search at temperature=0.6" results in the Tuning section below were measured against
the buggy nightly build, before this was diagnosed — see "Corrected search, on the fixed `v0.24.0`
image" further down for the re-run and the actual final `num_speculative_tokens` choice.

## Incident: engine-killing OOM on a large real-world request

A real agent client (JetBrains Junie) sent a request with a ~20k-token prompt (huge system prompt
+ 20 tool schemas) and the whole engine crashed — not just that request:

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 272.00 MiB. GPU 0 has a total
capacity of 31.35 GiB of which 183.88 MiB is free...
vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue.
```

It was the very first and only request sent to that server instance — no buildup from prior
traffic, a pure single-request OOM. The traceback pointed at a prefill activation buffer sized
`(s18, 17408)` (`17408` is the model's FFN intermediate dimension; `s18` is the prefill chunk
size). That chunk size is set by `--max-num-batched-tokens`, which had been bumped to `8192`
earlier in this session specifically to silence a vLLM "suboptimal performance" warning — larger
chunks mean proportionally larger per-layer activation buffers, and we're already right at the
32GB VRAM ceiling. Reproduced reliably against `test.json` (the exact captured request) at 8192,
fixed by dropping to `4096` — verified against the same request afterward (200 OK, correct tool
call, ~5s).

**This surfaced a mismatch between how the server was tuned and how it's actually used.** The
`num_speculative_tokens` and `max-num-seqs` values up to this point were tuned assuming some
concurrent-request capacity (`--max-num-seqs 64`), but this deployment's real workload is
**strictly sequential single requests, often very long ones** — never concurrent. That means
concurrency headroom is pure waste: it reserves Mamba-cache-block and CUDA-graph memory for
simultaneous requests that will never happen, memory that would be far more useful spent on a
longer context window for the one request that's actually running. Reconfigured accordingly:

- `--max-num-seqs 4` (down from 64) — a small margin above the true requirement of 1, not
  provisioned for real concurrency.
- CUDA-graph capture sizes trimmed to `[1, 2, 4, num_speculative_tokens+1]` (dropped the `8` that
  only existed to support batches larger than `max-num-seqs` would ever produce).
- `--max-model-len` raised from `32768` to `128000` — using the memory freed above. First tried
  `131072`; failed at startup by a hair (`needs 5.24 GiB, 5.24 GiB available` — 176 tokens short of
  fitting), so backed off to `128000` for headroom instead of chasing the exact ceiling.
- `--max-num-batched-tokens 4096` — the OOM fix above, kept conservative rather than pushed back up,
  since large chunks are exactly what caused the crash and this deployment's prompts are expected
  to be large.

Resulting capacity: `GPU KV cache size: 129,306 tokens`, `Maximum concurrency for 128,000 tokens
per request: 1.01x` — i.e. sized for almost exactly one full-length request at a time, which
matches the actual workload instead of wasting memory on unused concurrency. (`max-model-len` was
lowered again to `120000` shortly after this — see prefix caching below, which needs a bit more
memory for its own bookkeeping and pushed the same razor-thin budget over the edge a second time.)

## Prefix caching: 26s → 1.2s on repeated-prefix agent requests

The actual production workload turned out to be an agentic coding client (JetBrains Junie)
sending a long-running tool-use session: every request resends the *entire* growing conversation
(huge system prompt + ~20 tool schemas + all prior turns), appending only a small amount of new
content each time. Captured 3 consecutive real requests from that session and replayed them
directly against the server (saved in `requests/` for reference):

| Request | prompt_tokens | new vs. previous | duration |
|---|---|---|---|
| A | 82,511 | — | 26.15s |
| B | 82,629 | +118 tokens | 26.33s |
| C | 82,840 | +211 tokens | 26.58s |

Despite each turn adding only ~100-200 new tokens (and producing a tiny ~60-token tool-call
response), every request took the same ~26s — because **prefix caching was disabled**, so each one
re-prefilled the entire 82k+ token conversation from scratch regardless of how little was new.

Root cause, found in vLLM's own source
(`vllm/config/model.py`, `is_prefix_caching_supported`): `"Hybrid models do not support prefix
caching since the feature is still experimental."` This model's hybrid Gated-DeltaNet/full-attention
architecture puts it in that bucket, so vLLM silently defaults prefix caching to *off* for it —
not because the feature doesn't apply, just that it isn't promoted to stable yet for this
architecture family.

Enabled with `--enable-prefix-caching` (`ENABLE_PREFIX_CACHING=1`, the new default) and replayed
the identical 3 requests:

| Request | duration | speedup |
|---|---|---|
| A (cold — nothing cached yet for this prefix) | 28.77s | — (expected, same as before) |
| B (98%+ of content already cached) | **1.20s** | **24x** |
| C (98%+ of content already cached) | **1.40s** | **19x** |

Output stayed coherent across all three (sensible `search_paths_by_glob` / `open_entire_file` tool
calls with real, plausible paths) — no sign of the "experimental" label causing incorrect or
garbled output in this testing, though it's worth continued attention given vLLM's own caveat.
Enabling it did cost a bit more KV-cache-adjacent memory, which is why `--max-model-len` was
lowered from `128000` to `120000` at the same time (see the note in the OOM section above) — the
first attempt at `128000` failed to start by the same kind of razor-thin margin as before.

## Performance (measured on this machine)

RTX 5090, driver 595.71.05, `vllm/vllm-openai:nightly` (`0.23.1rc1.dev799+g69715823d`), config as
in `serve.sh` (CUDA graphs enabled for batch sizes 1/2/4/8, `--max-model-len 32768`).

| Test | Result |
|---|---|
| Single-request decode, no speculative decoding | ~74 tok/s |
| Single-request decode, **with MTP speculative decoding** | **~116 tok/s** |
| Prefill (8010-token prompt) | ~4,160 tok/s |
| 4 concurrent requests (no spec. decoding) | ~58 tok/s/request → **233 tok/s** aggregate |
| 8 concurrent requests (no spec. decoding) | ~48 tok/s/request → **386 tok/s** aggregate |
| 16 concurrent requests (no spec. decoding) | ~27 tok/s/request → **424 tok/s** aggregate |

For reference, RTX 5090 memory bandwidth is 1.79 TB/s and the checkpoint is 20.42 GiB, so a
*naive* memory-bandwidth-bound dense-model decode step (one token verified per full-model pass)
tops out around **88 tok/s**. The 74 tok/s non-speculative number is ~84% of that. Speculative
decoding *exceeds* this naive ceiling (116 tok/s) because each verify pass confirms more than one
token per full read of the weights, when the draft is right.

### Speculative decoding: 74 → 116 tok/s (1.5x more)

Draft-acceptance rate with `num_speculative_tokens=2`, measured via `/metrics`
(`vllm:spec_decode_num_accepted_tokens_per_pos_total`): **74% for the 1st speculative token,
61% (conditional) for the 2nd**. That's a strong acceptance rate for a same-checkpoint MTP head —
expected, since it's trained jointly with the target model rather than being a separately-trained
approximation. Concurrency capacity drops slightly to accommodate the drafter's own cache
(3.4x instead of 5.2x at 32768 context) — irrelevant for single-stream use, worth knowing if you
also care about concurrent throughput.

`num_speculative_tokens=1` got ~111 tok/s; bumping to 2 added another ~5 tok/s for negligible
extra cost, so `serve.sh` uses 2. Diminishing returns are visible in the acceptance rate dropping
per position, as expected — a 3rd speculative token would likely add little.

### First attempt: 20 tok/s, then fixed to 74 tok/s (3.6x)

The first working config used `--enforce-eager` (disables `torch.compile`/CUDA graphs entirely)
to dodge an OOM during startup — see the section above. That got single-stream decode to only
~20 tok/s, just 23% of the theoretical peak. At batch size 1, per-layer Python/kernel-launch
overhead dominates without graphs to replay, so eager mode was the main tax, not the model or
quantization format. Swapping to `--max-cudagraph-capture-size 8` (captures graphs for small
batch sizes only, instead of disabling them) recovered CUDA graphs for exactly the batch sizes
that matter here, without reintroducing the OOM. That's the config `serve.sh` now uses.

Notes:
- Concurrency scaling is no longer flat like it was under `--enforce-eager`: batch sizes beyond 8
  fall outside the captured graph range (16 concurrent requests drops to ~27 tok/s/request), since
  only sizes `[1, 2, 4, 8]` get the full graph-replay benefit. Aggregate throughput still climbs
  with concurrency (233 → 386 → 424 tok/s), just with diminishing per-request speed past 8-way.
  If concurrent throughput matters more than single-stream latency for your use case, raising
  `--max-cudagraph-capture-size` (e.g. to 32 or 64) would trade some startup VRAM headroom for
  better scaling at higher concurrency — the same OOM risk from the original attempt applies, so
  keep `--max-model-len` low if you go that direction.
- The **Marlin weight-only fallback kernel** (see above — no native FP4 tensor-core path on
  consumer Blackwell) is the remaining ~16% gap to the theoretical bandwidth-bound ceiling. That's
  inherent to this GPU generation running NVFP4 checkpoints, not something fixable via server
  flags.

## Tuning `num_speculative_tokens`

Two scripts automate finding a good value, both driving the server through `serve.sh` via the
`NUM_SPECULATIVE_TOKENS` env var and hitting it with the fixed prompt
`"Write 1000 text about kotlinx coroutines"` (`chat_template_kwargs.enable_thinking=false` — this
model's reasoning trace on that prompt doesn't reliably terminate even after 16k+ tokens, so
thinking mode is disabled for benchmarking to get a bounded, comparable measurement):

- **`benchmark_spec_tokens.sh`** — fixed sweep over a hardcoded list of N values (`0 1 2 3 4 6 8`),
  3 runs each, averaged. Simple and exhaustive over its list, but doesn't adapt to where the peak
  actually is.
- **`benchmark_spec_tokens_smart.sh`** — adaptive search: reconfirms a baseline N, then takes
  increasing-size steps (+4, +5, +6, ...) while throughput keeps climbing, and once it sees a
  non-improving step, binary-searches the interval between the last-improving and first-declining
  point to home in on the peak. Far fewer restarts than sweeping a wide fixed range.

Both scripts restart the container for every N tested (~90-150s each) and cache results per-N to
`spec_tokens_*_results.csv`; `bench_request.py` (shared by both) is the actual request-runner
(`--prompt`, `--runs`, `--max-tokens`, `--temperature`).

### Fixed sweep at temperature=0 (`benchmark_spec_tokens.sh`)

| N | avg tok/s |
|---|---|
| 0 | 74.0 |
| 1 | 122.0 |
| 2 | 151.6 |
| 3 | 184.3 |
| 4 | 201.8 |
| 6 | 231.1 |
| 8 | **129.1** ← artifact |

N=8 looked like a cliff — but it wasn't real. At the time, `serve.sh` hardcoded
`--max-cudagraph-capture-size 8`, capturing graphs only for sizes `[1, 2, 4, 8]`. A single-stream
verify step needs `num_speculative_tokens + 1` tokens per pass — 7 for N=6 (fits, fast), but 9 for
N=8 (exceeds the cap, falls back to the slow non-graph path for every step). The throughput was
still climbing at N=6; N=8 just hit an infrastructure ceiling we'd built ourselves. Fixed by making
`serve.sh` compute the required capture size per-N instead of hardcoding it (see above).

### Adaptive search at temperature=0.6 (`benchmark_spec_tokens_smart.sh`)

With the capture-size fix in place and temperature raised to 0.6 (to check the result holds under
non-greedy sampling, not just deterministic decoding):

| N | avg tok/s |
|---|---|
| 6 | 150.4 |
| 8 | 227.8 |
| **9** | **245.8** ← selected |
| 10 | 149.5 |

Search path: baseline N=6 → step to N=10 (essentially flat vs. N=6, so treated as the top of the
climb) → binary search bisected to N=8, then N=9 → N=9 beat both neighbors, search converged.

**Caveat (later found to be more than sampling noise):** at temperature=0.6 the model sometimes
stopped generating early and sometimes ran to the `max_tokens` cap, in a pattern that looked like
ordinary sampling variance at the time. It wasn't — see the next section.

### The real cause of the "sampling noise": a vLLM nightly bug, not noise

All of the above was measured on `vllm/vllm-openai:nightly` (`0.23.1rc1.dev799+g69715823d`), which
has a since-confirmed regression: on consumer Blackwell (SM120, e.g. RTX 5090) this model
intermittently collapses into repeated-token garbage (`"d d d d..."`, or a sentence looped
verbatim forever), confirmed by multiple independent reports on
[the model's HF discussions](https://huggingface.co/nvidia/Qwen3.6-27B-NVFP4/discussions/4), all
pointing at the same fix: the stable `v0.24.0` release. At `temperature=0` this meant the model
would never emit EOS once it fell into the loop (generation ran past 16k tokens with no sign of
stopping in earlier manual testing); at `temperature=0.6` it randomly stumbled in and out of the
loop, which is exactly the "short completion vs. full-length" pattern that confounded the N=9
result above. `serve.sh` now pins `vllm/vllm-openai:v0.24.0` instead of `:nightly` (see the
image-tag note further down this file) — confirmed fixed by 7 repeat generations (2 at temp=0, 5
at temp=0.6) all producing coherent output with a clean `finish_reason: stop`.

### Corrected search, on the fixed `v0.24.0` image

Same prompt, same temperature=0.6, re-run in two passes: the adaptive search first (started at
N=6, found a *declining* trend this time — the opposite shape from the buggy run above, confirming
the earlier "climb" was largely a bug artifact), then a fixed sweep over N=0-6 to fill in the
region the adaptive search's upward-only climb logic couldn't reach:

| N | avg tok/s |
|---|---|
| 0 (baseline) | 69.6 |
| 1 | 93.8 |
| 2 | 114.4 |
| 3 | 128.8 |
| 4 | 132.5 |
| **5** | **135.1** ← selected |
| 6 | 131.4 |
| 7 | 122.4 |
| 8 | 120.7 |
| 10 | 110.5 |

This time the curve is clean and unimodal — rises smoothly to N=5, then declines — unlike the
noisy, bug-influenced shape from the nightly run. `serve.sh` now defaults to
`NUM_SPECULATIVE_TOKENS=5`.

**Lesson:** the adaptive search's "climb with increasing step size" approach only explores upward
from its starting point, so when the true peak happens to be *below* the chosen starting N (as it
was here), it can't find it on its own — it needs a fixed sweep (or a lower starting point) to
cover that region. Worth keeping in mind if `benchmark_spec_tokens_smart.sh` is reused with a
different starting `START_N`.
