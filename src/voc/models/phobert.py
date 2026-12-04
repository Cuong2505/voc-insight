"""Fine-tuned PhoBERT (vinai/phobert-base-v2) for aspect-based sentiment analysis.

Architecture: PhoBERT encoder -> [CLS] representation -> one 4-way softmax per aspect
(none / Positive / Negative / Neutral). This enforces at most one sentiment per aspect,
matching the data. ``predict_proba`` returns the usual (n, 30) matrix (sentiment
probabilities in ``LABELS`` order) so every model shares the same decoding and metrics.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from voc.metrics import decode
from voc.preprocess import ASPECTS, SENTIMENTS, segment

BASE_MODEL = "vinai/phobert-base-v2"
N_CLASSES = len(SENTIMENTS) + 1  # index 0 = aspect not mentioned


class AspectHead(nn.Module):
    """PhoBERT encoder with one (len(SENTIMENTS)+1)-way classifier per aspect."""

    def __init__(self, encoder: nn.Module, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, len(ASPECTS) * N_CLASSES)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return logits of shape (batch, n_aspects, N_CLASSES)."""
        cls = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.classifier(self.dropout(cls)).view(-1, len(ASPECTS), N_CLASSES)


def labels_to_classes(y: np.ndarray) -> np.ndarray:
    """(n, 30) multi-hot -> (n, 10) class ids (0 = none, 1..3 = sentiment index + 1)."""
    y3 = np.asarray(y).reshape(len(y), len(ASPECTS), len(SENTIMENTS))
    return np.where(y3.max(axis=2) > 0, y3.argmax(axis=2) + 1, 0).astype(np.int64)


def logits_to_proba(logits: torch.Tensor) -> np.ndarray:
    """(n, 10, 4) logits -> (n, 30) sentiment probabilities."""
    p = torch.softmax(logits.float(), dim=-1)[..., 1:]
    return p.reshape(p.shape[0], -1).cpu().numpy()


class PhoBertABSA:
    """Inference wrapper: raw comments in, (n, 30) probabilities / predictions out."""

    def __init__(self, model: AspectHead, tokenizer, max_length: int = 160, threshold: float = 0.5,
                 device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.threshold = threshold

    @staticmethod
    def prepare(texts: Sequence[str]) -> list[str]:
        """Normalize and word-segment (same function as in training)."""
        return [segment(t) for t in texts]

    def encode(self, segmented: Sequence[str]) -> dict[str, torch.Tensor]:
        return self.tokenizer(list(segmented), padding=True, truncation=True, max_length=self.max_length,
                              return_tensors="pt")

    @torch.inference_mode()
    def predict_proba_segmented(self, segmented: Sequence[str], batch_size: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(segmented), batch_size):
            enc = self.encode(segmented[i : i + batch_size])
            logits = self.model(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
            out.append(logits_to_proba(logits))
        return np.concatenate(out) if out else np.zeros((0, len(ASPECTS) * len(SENTIMENTS)))

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return self.predict_proba_segmented(self.prepare(texts))

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return decode(self.predict_proba(texts), self.threshold, one_sentiment_per_aspect=True)

    def save(self, directory: str | Path) -> None:
        """Save weights, encoder config, tokenizer and inference settings to ``directory``."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), d / "model.pt")
        self.model.encoder.config.save_pretrained(d)
        self.tokenizer.save_pretrained(d)
        (d / "voc_config.json").write_text(
            json.dumps({"base_model": BASE_MODEL, "max_length": self.max_length, "threshold": self.threshold,
                        "aspects": list(ASPECTS), "sentiments": list(SENTIMENTS)}, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: str | Path, device: str | None = None) -> PhoBertABSA:
        """Load a model saved with :meth:`save` (no internet access needed)."""
        d = Path(directory)
        cfg = json.loads((d / "voc_config.json").read_text(encoding="utf-8"))
        encoder = AutoModel.from_config(AutoConfig.from_pretrained(d), add_pooling_layer=False)
        model = AspectHead(encoder)
        model.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
        tokenizer = AutoTokenizer.from_pretrained(d)
        return cls(model, tokenizer, cfg["max_length"], cfg["threshold"], device)
