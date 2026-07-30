#!/usr/bin/env python3
"""Deterministic prompt set for A/B-ing quantization changes.

Runs at temperature 0 and writes JSON so two server configs can be diffed.
Includes a long-context needle test, since activation quantization tends to
show up as retrieval failure over long prompts before it shows up on short ones.
"""
import json
import sys
import urllib.request

URL = "http://localhost:8000/v1/chat/completions"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "nvidia/Qwen3.6-27B-NVFP4"

FILLER = ("The quarterly logistics report noted routine variance in regional "
          "throughput, with no material deviation from forecast. ")


def needle_prompt():
    # ~10k tokens of filler with one fact buried in the middle.
    pad = FILLER * 700
    half = len(pad) // 2
    return (pad[:half]
            + " IMPORTANT: The access code for the Rotterdam depot is 74-ALPHA-91. "
            + pad[half:]
            + "\n\nWhat is the access code for the Rotterdam depot?")


PROMPTS = [
    ("math_multistep", "A train travels 120 km in 1.5 hours, then 200 km in 2 hours. "
                       "What is its average speed over the whole trip? Show the calculation."),
    ("arithmetic", "Compute 17 * 24 + 361. Give only the final number."),
    ("code_predict", "What does this Python print?\n"
                     "xs=[3,1,2]\nxs.sort()\nprint(xs[::-1])"),
    ("factual", "In which year did the Chernobyl disaster occur, and in which country is the site today?"),
    ("format_follow", "List exactly three fruits as a JSON array of strings. Output only the JSON."),
    ("logic", "Alice is older than Bob. Bob is older than Carol. Who is youngest?"),
    ("negation", "Name a mammal that cannot jump. Answer in one short sentence."),
    ("needle_10k", needle_prompt()),
]


def ask(prompt, max_tokens=250):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"].strip(), d["usage"]["prompt_tokens"]


out = {}
for name, p in PROMPTS:
    try:
        text, ptok = ask(p)
        out[name] = text
        print(f"--- {name} (prompt_tokens={ptok}) ---\n{text[:300]}\n")
    except Exception as e:
        out[name] = f"ERROR: {e}"
        print(f"--- {name} --- ERROR: {e}\n")

json.dump(out, open(sys.argv[1], "w"), indent=1)
print("wrote", sys.argv[1])
