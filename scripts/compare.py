"""Compare baseline, PhoBERT and Gemini on the same test rows -> reports/comparison.md (+ json).

Inputs (all produced by earlier scripts): reports/baseline_metrics.json, baseline_test_proba.npy,
phobert_metrics.json, phobert_test_proba.npy, onnx_metrics.json, llm_sample_ids.json, gemini_<model>.json.
"""

from __future__ import annotations

import json

import numpy as np

from voc.data import load_split
from voc.metrics import decode, evaluate
from voc.models.gemini import labels_to_proba
from voc.preprocess import to_multi_hot
from voc.report import REPORTS, save_json, summary_table

# USD per 1M tokens, Standard tier, from https://ai.google.dev/gemini-api/docs/pricing (checked 2026-12-05).
# Thinking tokens are billed as output.
GEMINI_PRICES = {
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50, "note": ""},
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75,
                         "note": "introductory price until 2026-12-31; $1.50 / $7.50 from 2027-01-01"},
}
GEMINI_MODELS = [m for m in GEMINI_PRICES if (REPORTS / f"gemini_{m}.json").exists()]


DECISION = """- **Accuracy:** on the same 300 comments PhoBERT scores {pho:.3f} aspect+sentiment macro-F1 vs {gem:.3f} for Gemini
  zero-shot and {base:.3f} for TF-IDF + LR; on the full test set it beats the baseline by {gain:.1f} points.
- **Speed:** ~31 ms per comment on a laptop CPU (no GPU needed to serve) vs ~450 ms per comment for Gemini even
  when 10 comments share one request.
- **Cost and control:** no per-call fee, works offline, and customer comments never leave the company's servers.
  Gemini would cost about ${cost:.2f} per 10,000 comments at today's list price, and is exposed to price
  changes and outages (seen on 2026-12-05).
- **Where the LLM still helps:** no training data needed and new aspects can be added by editing the prompt;
  that makes it a good tool for the weekly written report (one call per week, not per comment) and for
  labelling new data.
- **Trade-off accepted:** the 538 MB fp32 ONNX model is served rather than the int8 one (half the size), because
  int8 cost ~2.5 F1 points on test (see `reports/onnx.md`).
"""


def load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def main() -> None:
    test = load_split("test")
    y = to_multi_hot(test["labels"])
    ids = load("llm_sample_ids.json")
    base, pho, onnx = load("baseline_metrics.json"), load("phobert_metrics.json"), load("onnx_metrics.json")
    base_pred = decode(np.load(REPORTS / "baseline_test_proba.npy"), base["best_params"]["threshold"], True)
    pho_pred = decode(np.load(REPORTS / "phobert_test_proba.npy"), pho["best_epoch"]["threshold"], True)

    sample_rows = {"TF-IDF + LR": evaluate(y[ids], base_pred[ids]), "PhoBERT fine-tuned": evaluate(y[ids], pho_pred[ids])}
    gem = {}
    for m in GEMINI_MODELS:
        g = load(f"gemini_{m}.json")
        pred = labels_to_proba([p["pred"] for p in g["predictions"]]).astype(int)
        sample_rows[f"Gemini zero-shot ({m})"] = evaluate(y[ids], pred)
        price = GEMINI_PRICES[m]
        cost = 10_000 * (g["tokens"]["input_per_comment"] * price["input"]
                         + g["tokens"]["output_per_comment"] * price["output"]) / 1e6
        gem[m] = {"cost_10k_usd": cost, "ms_per_comment": g["latency"]["ms_per_comment_amortized"],
                  "s_per_request": g["latency"]["mean_s_per_request"], "tokens": g["tokens"],
                  "retries": g["retries"], "price": price}
    full_rows = {"TF-IDF + LR": base["test"]["summary"], "PhoBERT fine-tuned": pho["test"]["summary"]}

    fp32 = onnx["onnx"]["ONNX fp32"]
    int8 = next(v for k, v in onnx["onnx"].items() if k.startswith("ONNX int8"))
    lat = pho["latency_ms_per_comment"]
    speed = [
        ("TF-IDF + LR", "CPU, one per call", f"{base['latency_ms_per_comment']['single']:.1f}",
         f"{base['latency_ms_per_comment']['batch'] * 10:.0f} s CPU", "$0 (no API fee)"),
        ("PhoBERT (PyTorch, GPU)", f"{pho['gpu']}, one per call", f"{lat['gpu_single']:.1f}",
         f"{lat['gpu_batch'] * 10:.0f} s GPU", "$0 (no API fee)"),
        ("PhoBERT (ONNX fp32, deployed)", "CPU, one per call", f"{fp32['cpu_single_ms_per_comment']:.1f}",
         f"{fp32['cpu_batch_ms_per_comment'] * 10:.0f} s CPU", "$0 (no API fee)"),
        ("PhoBERT (ONNX int8, fallback)", "CPU, one per call", f"{int8['cpu_single_ms_per_comment']:.1f}",
         f"{int8['cpu_batch_ms_per_comment'] * 10:.0f} s CPU", "$0 (no API fee)"),
    ]
    for m, g in gem.items():
        note = f" ({g['price']['note']})" if g["price"]["note"] else ""
        speed.append((f"Gemini {m}", "API, 10 comments per request", f"{g['ms_per_comment']:.0f}",
                      f"{g['ms_per_comment'] * 10 / 60:.0f} min sequential", f"${g['cost_10k_usd']:.2f}{note}"))
    speed_md = "\n".join(f"| {a} | {b} | {c} | {d} | {e} |" for a, b, c, d, e in speed)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    per = pd.DataFrame({"TF-IDF + LR": {a: v["sentiment"] for a, v in base["test"]["per_aspect"].items()},
                        "PhoBERT": {a: v["sentiment"] for a, v in pho["test"]["per_aspect"].items()}})
    per = per.sort_values("PhoBERT")
    ax = per.plot.barh(figsize=(7, 5), color=["#adb5bd", "#2a9d8f"], width=0.8)
    ax.set_xlabel("aspect+sentiment F1 (test)"); ax.set_xlim(0, 1); ax.set_title("Per-aspect F1 on the full test set")
    ax.legend(loc="lower right"); plt.tight_layout(); plt.savefig(REPORTS / "figures" / "per_aspect_f1.png", dpi=150)

    save_json({"sample_300": sample_rows, "full_test": full_rows, "gemini": gem}, "comparison_metrics.json")
    md = f"""# Comparison: TF-IDF + LR vs fine-tuned PhoBERT vs Gemini zero-shot

All numbers come from `reports/*_metrics.json`, `reports/gemini_*.json` (produced by the scripts in `scripts/`).
Hyper-parameters and thresholds were chosen on dev only. The Gemini sample is a fixed random subset of
{len(ids)} test comments (seed 42, `reports/llm_sample_ids.json`); local models are scored on the same rows
and on the full test set.

## Accuracy on the same {len(ids)} test comments

{summary_table(sample_rows)}

## Accuracy on the full test set (n = {len(test)}, local models only)

{summary_table(full_rows)}

## Latency and cost

| Model | Setting | ms / comment | Time for 10,000 comments | Cost for 10,000 comments |
|---|---|---:|---:|---:|
{speed_md}

Gemini cost = measured tokens per comment × list price (USD / 1M tokens, Standard tier, checked 2026-12-05:
""" + "; ".join(f"{m}: input ${p['input']}, output ${p['output']}" for m, p in GEMINI_PRICES.items() if m in gem) + """;
thinking tokens are billed as output). Local models have no per-call fee; their cost is the machine they run on.

A second LLM, `gemini-3.8-flash`, was also tried on the same sample on 2026-12-05, but the API returned
`503 UNAVAILABLE` ("high demand") for most requests (only 4 of 30 batches completed after ~1 hour of retries),
so it is not reported. The 4 completed batches are kept in `reports/llm_cache/` and the run can be resumed with
`python scripts/run_llm.py --model gemini-3.8-flash`.

## Decision: deploy fine-tuned PhoBERT

""" + DECISION.format(
        pho=sample_rows["PhoBERT fine-tuned"]["aspect_sentiment_macro_f1"],
        gem=sample_rows[f"Gemini zero-shot ({GEMINI_MODELS[0]})"]["aspect_sentiment_macro_f1"],
        base=sample_rows["TF-IDF + LR"]["aspect_sentiment_macro_f1"],
        gain=100 * (full_rows["PhoBERT fine-tuned"]["aspect_sentiment_macro_f1"]
                    - full_rows["TF-IDF + LR"]["aspect_sentiment_macro_f1"]),
        cost=gem[GEMINI_MODELS[0]]["cost_10k_usd"])
    (REPORTS / "comparison.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
