"""TF-IDF + One-vs-Rest Logistic Regression baseline."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion

from voc.metrics import decode
from voc.preprocess import segment


class TfidfBaseline:
    """Word (segmented) + character TF-IDF features, one logistic regression per label."""

    def __init__(self, C: float = 4.0, class_weight: str | None = None, threshold: float = 0.5) -> None:
        self.C = C
        self.class_weight = class_weight
        self.threshold = threshold
        self.features = FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"\S+")),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
                                         max_features=200_000)),
            ]
        )
        self.clf = OneVsRestClassifier(
            LogisticRegression(C=C, class_weight=class_weight, max_iter=2000, solver="liblinear")
        )

    @staticmethod
    def prepare(texts: Sequence[str]) -> list[str]:
        """Normalize and word-segment raw comments."""
        return [segment(t) for t in texts]

    def fit(self, segmented: Sequence[str], y: np.ndarray) -> TfidfBaseline:
        """Fit on already segmented texts (see :meth:`prepare`)."""
        self.clf.fit(self.features.fit_transform(segmented), y)
        return self

    def predict_proba_segmented(self, segmented: Sequence[str]) -> np.ndarray:
        return self.clf.predict_proba(self.features.transform(segmented))

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """(n, 30) label probabilities for raw comments."""
        return self.predict_proba_segmented(self.prepare(texts))

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        """(n, 30) 0/1 predictions, at most one sentiment per aspect."""
        return decode(self.predict_proba(texts), self.threshold, one_sentiment_per_aspect=True)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> TfidfBaseline:
        return joblib.load(path)
