"""Evaluation metrics for aspect-based sentiment analysis on UIT-ViSFD.

Predictions and gold labels are (n_samples, 30) 0/1 matrices in ``LABELS`` order
(10 aspects x 3 sentiments). Reported metrics:

* ``aspect_sentiment_macro_f1`` (primary): for each aspect, F1 over its three
  ``aspect#sentiment`` labels pooled together, then the mean over the 10 aspects.
* ``aspect_detection_macro_f1``: same, but only whether an aspect is mentioned.
* ``label_macro_f1``: unweighted mean F1 over the 30 labels (harsh on rare labels).
* ``micro_f1``: F1 over all 30 labels pooled.
"""

from __future__ import annotations

import numpy as np

from voc.preprocess import ASPECTS, LABELS, SENTIMENTS

_N_SENT = len(SENTIMENTS)


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    """F1 = 2TP / (2TP + FP + FN); defined as 1.0 when there is nothing to find or predict."""
    denom = 2 * tp + fp + fn
    return 1.0 if denom == 0 else 2 * tp / denom


def _counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, fp, fn


def _check(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    if y_true.shape != y_pred.shape or y_true.ndim != 2 or y_true.shape[1] != len(LABELS):
        raise ValueError(f"Expected two (n, {len(LABELS)}) matrices, got {y_true.shape} and {y_pred.shape}")
    return y_true, y_pred


def per_aspect_f1(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, dict[str, float]]:
    """Per aspect: ``detection`` F1 and pooled ``sentiment`` F1 plus gold ``support``."""
    y_true, y_pred = _check(y_true, y_pred)
    out: dict[str, dict[str, float]] = {}
    for i, aspect in enumerate(ASPECTS):
        cols = slice(i * _N_SENT, (i + 1) * _N_SENT)
        t, p = y_true[:, cols], y_pred[:, cols]
        out[aspect] = {
            "detection": f1_from_counts(*_counts(t.max(axis=1), p.max(axis=1))),
            "sentiment": f1_from_counts(*_counts(t, p)),
            "support": int(t.sum()),
        }
    return out


def per_label_f1(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """F1 for each of the 30 ``aspect#sentiment`` labels."""
    y_true, y_pred = _check(y_true, y_pred)
    return {label: f1_from_counts(*_counts(y_true[:, j], y_pred[:, j])) for j, label in enumerate(LABELS)}


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Summary metrics (see module docstring)."""
    y_true, y_pred = _check(y_true, y_pred)
    aspects = per_aspect_f1(y_true, y_pred)
    return {
        "aspect_sentiment_macro_f1": float(np.mean([a["sentiment"] for a in aspects.values()])),
        "aspect_detection_macro_f1": float(np.mean([a["detection"] for a in aspects.values()])),
        "label_macro_f1": float(np.mean(list(per_label_f1(y_true, y_pred).values()))),
        "micro_f1": f1_from_counts(*_counts(y_true, y_pred)),
    }


def decode(proba: np.ndarray, threshold: float = 0.5, one_sentiment_per_aspect: bool = False) -> np.ndarray:
    """Turn (n, 30) probabilities into 0/1 predictions.

    With ``one_sentiment_per_aspect`` only the most likely sentiment of each aspect
    is kept when several pass the threshold.
    """
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(np.int8)
    if one_sentiment_per_aspect:
        n = proba.shape[0]
        p3 = proba.reshape(n, len(ASPECTS), _N_SENT)
        keep = np.zeros_like(p3, dtype=np.int8)
        best = p3.argmax(axis=2)
        np.put_along_axis(keep, best[..., None], 1, axis=2)
        pred = pred * keep.reshape(n, -1)
    return pred
