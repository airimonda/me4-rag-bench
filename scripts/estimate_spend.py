#!/usr/bin/env python3
"""Estimate a run's LLM spend for other answer models, from a real run's measured token counts.

    python3 scripts/estimate_spend.py RUN_DIR [--models id1,id2,...] [--prices prices.json]

Tokens per answer are measured per layer from RUN_DIR/proxy.jsonl (calls tagged gold / e2e / crag,
divided by the answers in answers.jsonl, warm-ups excluded). Prices are OpenRouter list prices from
https://openrouter.ai/api/v1/models (or a saved copy via --prices). Output: a Markdown table for the
official (class-v1) and full answer counts.

Limits, printed with the table: the token counts are those of the measured system's prompts and the
measured model's tokenizer; reasoning models also bill hidden reasoning tokens as output; list prices
ignore provider prompt caching (the measured run's billed cost is shown for comparison); ingest-time
LLM calls are not included.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

PRICES_URL = "https://openrouter.ai/api/v1/models"
COUNTS = {"official": {"gold": 200, "e2e": 200, "crag": 400}, "full": {"gold": 533, "e2e": 533, "crag": 1335}}
AXIS_PHASE = {2: "gold", 3: "e2e", 4: "crag"}
DEFAULT_MODELS = [
    "minimax/minimax-m3.1-flash", "deepseek/deepseek-v4-flash", "qwen/qwen3.8-flash", "z-ai/glm-5.3-flash",
    "google/gemini-3.5-flash-lite", "openai/gpt-5-mini", "anthropic/claude-haiku-5.5", "meta-llama/llama-3.3-70b-instruct",
    "openai/gpt-5.4-mini", "moonshotai/kimi-k2.6", "google/gemini-3.5-flash", "x-ai/grok-4.7",
    "anthropic/claude-sonnet-5.5", "openai/gpt-5.2", "google/gemini-3.1-pro-preview", "anthropic/claude-opus-5.5",
    "openai/gpt-5.5",
]


def read_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def per_answer_tokens(run_dir: Path) -> tuple[dict, dict]:
    answers: dict = {}
    for a in read_jsonl(run_dir / "answers.jsonl"):
        answers[(a.get("axis"), a.get("qid"))] = a
    n = Counter(AXIS_PHASE[a["axis"]] for a in answers.values() if a.get("axis") in AXIS_PHASE and not a.get("warmup"))
    tok: dict = defaultdict(lambda: [0, 0, 0.0])
    models: Counter = Counter()
    for r in read_jsonl(run_dir / "proxy.jsonl"):
        ph = r.get("phase")
        if ph in ("gold", "e2e", "crag"):
            tok[ph][0] += r.get("prompt_tokens") or 0
            tok[ph][1] += r.get("completion_tokens") or 0
            tok[ph][2] += r.get("cost") or 0.0
            if r.get("model"):
                models[r["model"]] += 1
    rates = {ph: {"in": tok[ph][0] / n[ph], "out": tok[ph][1] / n[ph], "usd": tok[ph][2] / n[ph]}
             for ph in ("gold", "e2e", "crag") if n[ph]}
    return rates, {"answers": dict(n), "models": dict(models)}


def load_prices(src: str | None) -> dict:
    if src:
        data = json.loads(Path(src).read_text(encoding="utf-8"))
    else:
        with urllib.request.urlopen(PRICES_URL, timeout=30) as r:  # noqa: S310 (fixed https URL)
            data = json.load(r)
    return {m["id"]: (float(m["pricing"]["prompt"]), float(m["pricing"]["completion"]))
            for m in data.get("data", []) if m.get("pricing")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--models", help="comma-separated OpenRouter model ids")
    ap.add_argument("--prices", help="saved copy of the OpenRouter models JSON")
    a = ap.parse_args(argv)
    rates, info = per_answer_tokens(Path(a.run_dir))
    prices = load_prices(a.prices)
    ids = a.models.split(",") if a.models else DEFAULT_MODELS
    tot = {mode: (sum(c[p] * rates[p]["in"] for p in c if p in rates), sum(c[p] * rates[p]["out"] for p in c if p in rates))
           for mode, c in COUNTS.items()}
    billed = {mode: sum(c[p] * rates[p]["usd"] for p in c if p in rates) for mode, c in COUNTS.items()}
    print(f"Measured run: {a.run_dir} · answers {info['answers']} · answer models {info['models']}")
    print("Tokens per answer: " + ", ".join(f"{p} {rates[p]['in']:,.0f} in / {rates[p]['out']:,.0f} out" for p in rates))
    for mode in COUNTS:
        print(f"{mode}: {tot[mode][0] / 1e6:.2f} M in, {tot[mode][1] / 1e6:.2f} M out; billed at measured rate USD {billed[mode]:.2f}")
    print()
    print("| Answer model (OpenRouter id) | USD / M in | USD / M out | Official run | Full run |")
    print("|---|---|---|---|---|")
    for mid in ids:
        if mid not in prices:
            print(f"| `{mid}` | not listed | | | |", file=sys.stdout)
            continue
        pi, po = prices[mid]
        cost = {mode: tot[mode][0] * pi + tot[mode][1] * po for mode in COUNTS}
        print(f"| `{mid}` | {pi * 1e6:.2f} | {po * 1e6:.2f} | {cost['official']:.2f} | {cost['full']:.2f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
