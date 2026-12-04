"""Lightweight inference for the API and dashboard: PhoBERT exported to ONNX, no torch needed.

The fp32 graph is the default (same accuracy as PyTorch); set VOC_ONNX_FILE=model.int8.onnx for the
smaller int8 graph (about half the size and latency, ~2.5 F1 points lower on test, see reports/onnx.md).

The exported graph takes ``input_ids`` / ``attention_mask`` and returns logits (batch, 10, 4);
preprocessing (normalization + pyvi segmentation) is the same function used in training.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from voc.metrics import decode
from voc.preprocess import ASPECTS, LABELS, SENTIMENTS, segment

DEFAULT_MODEL_DIR = Path(os.environ.get("VOC_MODEL_DIR", "models/phobert-onnx"))
ONNX_FILE = os.environ.get("VOC_ONNX_FILE", "model.onnx")


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


@dataclass
class AspectPrediction:
    aspect: str
    sentiment: str
    confidence: float


class OnnxABSA:
    """ONNX Runtime wrapper with the same ``predict_proba`` contract as the training-time models."""

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR, onnx_file: str = ONNX_FILE,
                 threads: int | None = None) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        d = Path(model_dir)
        cfg = json.loads((d / "voc_config.json").read_text(encoding="utf-8"))
        self.max_length: int = cfg["max_length"]
        self.threshold: float = cfg["threshold"]
        self.tokenizer = AutoTokenizer.from_pretrained(d)
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(d / onnx_file), opts, providers=["CPUExecutionProvider"])

    def predict_proba_segmented(self, segmented: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """(n, 30) probabilities; comments are batched by length to minimise padding."""
        out = np.zeros((len(segmented), len(LABELS)), dtype=np.float32)
        order = np.argsort([len(s) for s in segmented], kind="stable")
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            enc = self.tokenizer([segmented[j] for j in idx], padding=True, truncation=True,
                                 max_length=self.max_length, return_tensors="np")
            logits = self.session.run(None, {"input_ids": enc["input_ids"].astype(np.int64),
                                             "attention_mask": enc["attention_mask"].astype(np.int64)})[0]
            p = _softmax(logits)[..., 1:]
            out[idx] = p.reshape(p.shape[0], -1)
        return out

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return self.predict_proba_segmented([segment(t) for t in texts])

    def analyze(self, texts: Sequence[str]) -> list[list[AspectPrediction]]:
        """Aspect–sentiment pairs with confidence (probability of the chosen sentiment) per comment."""
        return format_predictions(self.predict_proba(texts), self.threshold)


def format_predictions(proba: np.ndarray, threshold: float) -> list[list[AspectPrediction]]:
    """Decode (n, 30) probabilities into aspect predictions, at most one sentiment per aspect."""
    pred = decode(proba, threshold, one_sentiment_per_aspect=True)
    results = []
    for row_p, row in zip(proba, pred):
        items = []
        for j in np.flatnonzero(row):
            aspect, sentiment = LABELS[j].split("#")
            items.append(AspectPrediction(aspect, sentiment, round(float(row_p[j]), 4)))
        items.sort(key=lambda a: -a.confidence)
        results.append(items)
    return results


__all__ = ["ASPECTS", "SENTIMENTS", "AspectPrediction", "OnnxABSA", "format_predictions"]
