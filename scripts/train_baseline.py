"""Train the TF-IDF + Logistic Regression baseline, tune on dev, evaluate once on test.

Writes models/baseline.joblib, reports/baseline.md and reports/baseline_metrics.json.
"""

from __future__ import annotations

import itertools
import platform
import time

import numpy as np

from voc.data import load_split
from voc.metrics import decode, evaluate
from voc.models.baseline import TfidfBaseline
from voc.preprocess import to_multi_hot
from voc.report import REPORTS, aspect_table, evaluate_dict, measure_latency, save_json, summary_table

SEED = 42
GRID_C = (1.0, 4.0, 10.0)
GRID_WEIGHT = (None, "balanced")
THRESHOLDS = np.round(np.arange(0.15, 0.71, 0.05), 2)


def main() -> None:
    np.random.seed(SEED)
    train, dev, test = (load_split(s) for s in ("train", "dev", "test"))
    y_train, y_dev, y_test = (to_multi_hot(d["labels"]) for d in (train, dev, test))

    t0 = time.perf_counter()
    seg = {name: TfidfBaseline.prepare(d["comment"].tolist()) for name, d in (("train", train), ("dev", dev), ("test", test))}
    print(f"segmentation: {time.perf_counter() - t0:.1f}s")

    grid = []
    for C, weight in itertools.product(GRID_C, GRID_WEIGHT):
        model = TfidfBaseline(C=C, class_weight=weight).fit(seg["train"], y_train)
        proba = model.predict_proba_segmented(seg["dev"])
        for th in THRESHOLDS:
            score = evaluate(y_dev, decode(proba, th, one_sentiment_per_aspect=True))["aspect_sentiment_macro_f1"]
            grid.append({"C": C, "class_weight": weight, "threshold": float(th), "dev_f1": score})
        best_here = max((g for g in grid if g["C"] == C and g["class_weight"] == weight), key=lambda g: g["dev_f1"])
        print(f"C={C:<5} weight={weight!s:<9} best dev F1={best_here['dev_f1']:.4f} @ th={best_here['threshold']}")

    best = max(grid, key=lambda g: g["dev_f1"])
    print("best:", best)

    t0 = time.perf_counter()
    model = TfidfBaseline(C=best["C"], class_weight=best["class_weight"], threshold=best["threshold"])
    model.fit(seg["train"], y_train)
    train_time = time.perf_counter() - t0
    model.save("models/baseline.joblib")

    dev_pred = decode(model.predict_proba_segmented(seg["dev"]), model.threshold, True)
    test_pred = decode(model.predict_proba_segmented(seg["test"]), model.threshold, True)
    dev_m, test_m = evaluate(y_dev, dev_pred), evaluate(y_test, test_pred)

    texts = test["comment"].tolist()
    latency_single = measure_latency(model.predict, texts[:300])
    t0 = time.perf_counter()
    model.predict(texts)
    latency_batch = (time.perf_counter() - t0) * 1000 / len(texts)

    np.save(REPORTS / "baseline_test_proba.npy", model.predict_proba_segmented(seg["test"]).astype(np.float32))
    save_json(
        {
            "model": "tfidf_logreg",
            "best_params": best,
            "dev": dev_m,
            "test": evaluate_dict(y_test, test_pred),
            "latency_ms_per_comment": {"single": latency_single, "batch": latency_batch},
            "train_seconds": train_time,
            "hardware": f"{platform.processor()} (CPU)",
            "grid": grid,
        },
        "baseline_metrics.json",
    )

    md = f"""# Baseline: TF-IDF + Logistic Regression

**Setup.** Text is NFC-normalized, lowercased and word-segmented with pyvi. Features: word 1–2-gram TF-IDF
(segmented tokens) + character 2–5-gram TF-IDF. One logistic regression per label (30 = 10 aspects × 3 sentiments,
One-vs-Rest). At most one sentiment per aspect is kept (the gold data never has two). Seed {SEED}.

**Model selection on dev only.** Grid: C ∈ {list(GRID_C)}, class_weight ∈ {{None, balanced}},
threshold ∈ {THRESHOLDS.min()}–{THRESHOLDS.max()} (step 0.05), selected by dev aspect+sentiment macro-F1.
Best: C = {best['C']}, class_weight = {best['class_weight']}, threshold = {best['threshold']}.

## Results

{summary_table({"dev": dev_m, "test": test_m})}

## Per aspect (test)

{aspect_table(y_test, test_pred)}

## Speed (CPU, {platform.processor()})

- Training (final fit): {train_time:.1f} s
- Latency, one comment per call (incl. segmentation): {latency_single:.2f} ms/comment
- Throughput, whole test set in one batch: {latency_batch:.2f} ms/comment
  (≈ {latency_batch * 10_000 / 1000:.1f} s for 10,000 comments)

Metric definitions: see `src/voc/metrics.py`. Full numbers: `reports/baseline_metrics.json`.
"""
    (REPORTS / "baseline.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
