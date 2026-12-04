"""Run Gemini zero-shot ABSA on a fixed 300-comment sample of test (cached in reports/llm_cache/).

Writes reports/llm_sample_ids.json and reports/gemini_<model>.json (predictions, metrics, tokens, latency).
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from voc.data import load_split
from voc.metrics import evaluate
from voc.models.gemini import PROMPT_VERSION, GeminiABSA, labels_to_proba
from voc.preprocess import to_multi_hot
from voc.report import REPORTS, evaluate_dict, save_json

SEED = 42
SAMPLE_SIZE = 300


def sample_ids(n_test: int) -> list[int]:
    """Fixed sample of test row positions (seed 42), saved so every model uses the same rows."""
    path = REPORTS / "llm_sample_ids.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    ids = sorted(np.random.default_rng(SEED).choice(n_test, SAMPLE_SIZE, replace=False).tolist())
    path.write_text(json.dumps(ids), encoding="utf-8")
    return ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--min-interval", type=float, default=4.0, help="seconds between API calls (rate limit)")
    ap.add_argument("--max-retries", type=int, default=4)
    args = ap.parse_args()

    test = load_split("test")
    ids = sample_ids(len(test))
    sample = test.iloc[ids]
    texts = sample["comment"].tolist()

    llm = GeminiABSA(args.model, batch_size=args.batch_size, min_interval=args.min_interval,
                     max_retries=args.max_retries)
    labels, records = llm.predict_labels(texts)

    y_true = to_multi_hot(sample["labels"])
    y_pred = labels_to_proba(labels).astype(int)
    in_tok = sum(r["input_tokens"] for r in records)
    out_tok = sum(r["output_tokens"] for r in records)
    latency = [r["latency_s"] for r in records]
    result = {
        "model": args.model,
        "prompt_version": PROMPT_VERSION,
        "batch_size": args.batch_size,
        "n_comments": len(texts),
        "n_requests": len(records),
        "retries": sum(r.get("attempts", 1) - 1 for r in records),
        "metrics": evaluate_dict(y_true, y_pred),
        "tokens": {"input": in_tok, "output_incl_thinking": out_tok,
                   "input_per_comment": in_tok / len(texts), "output_per_comment": out_tok / len(texts)},
        "latency": {"mean_s_per_request": float(np.mean(latency)), "p95_s_per_request": float(np.percentile(latency, 95)),
                    "ms_per_comment_amortized": float(np.sum(latency) * 1000 / len(texts))},
        "predictions": [{"row": int(i), "index": int(sample.iloc[k]["index"]), "pred": labels[k]}
                        for k, i in enumerate(ids)],
    }
    save_json(result, f"gemini_{args.model}.json")
    print(json.dumps({k: v for k, v in result.items() if k != "predictions"}, indent=2))
    print(evaluate(y_true, y_pred))


if __name__ == "__main__":
    main()
