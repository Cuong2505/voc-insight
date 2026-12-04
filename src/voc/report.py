"""Helpers to write evaluation results as Markdown/JSON into reports/."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from voc.metrics import evaluate, per_aspect_f1

REPORTS = Path("reports")


def summary_table(rows: dict[str, dict[str, float]]) -> str:
    """Markdown table: one row per model/setting, columns = summary metrics."""
    cols = ["aspect_sentiment_macro_f1", "aspect_detection_macro_f1", "label_macro_f1", "micro_f1"]
    head = "| | Aspect+sentiment macro-F1 | Aspect detection macro-F1 | Label macro-F1 (30) | Micro-F1 |"
    lines = [head, "|---|---:|---:|---:|---:|"]
    for name, m in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{m[c]:.4f}" for c in cols) + " |")
    return "\n".join(lines)


def aspect_table(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    """Markdown table of per-aspect F1 (detection and aspect+sentiment)."""
    lines = ["| Aspect | Support | Detection F1 | Aspect+sentiment F1 |", "|---|---:|---:|---:|"]
    for aspect, v in per_aspect_f1(y_true, y_pred).items():
        lines.append(f"| {aspect} | {v['support']} | {v['detection']:.4f} | {v['sentiment']:.4f} |")
    return "\n".join(lines)


def measure_latency(predict: Callable[[Sequence[str]], object], texts: Sequence[str], warmup: int = 5) -> float:
    """Mean wall-clock milliseconds per comment when comments are sent one at a time."""
    for t in texts[:warmup]:
        predict([t])
    start = time.perf_counter()
    for t in texts:
        predict([t])
    return (time.perf_counter() - start) * 1000 / len(texts)


def save_json(obj: dict, name: str) -> Path:
    path = REPORTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def evaluate_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Summary + per-aspect metrics as a JSON-ready dict."""
    return {"summary": evaluate(y_true, y_pred), "per_aspect": per_aspect_f1(y_true, y_pred)}
