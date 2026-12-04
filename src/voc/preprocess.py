"""Label parsing, text normalization, word segmentation and date parsing for UIT-ViSFD."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from datetime import date, timedelta
from functools import lru_cache

import numpy as np

ASPECTS: tuple[str, ...] = (
    "BATTERY",
    "CAMERA",
    "DESIGN",
    "FEATURES",
    "GENERAL",
    "PERFORMANCE",
    "PRICE",
    "SCREEN",
    "SER&ACC",
    "STORAGE",
)
SENTIMENTS: tuple[str, ...] = ("Positive", "Negative", "Neutral")
LABELS: tuple[str, ...] = tuple(f"{a}#{s}" for a in ASPECTS for s in SENTIMENTS)
LABEL_INDEX: dict[str, int] = {label: i for i, label in enumerate(LABELS)}

# Relative dates ("2 tuần trước") are anchored to the day after the latest absolute
# date in the corpus (17/08/2020), i.e. the assumed crawl date.
CRAWL_DATE = date(2020, 8, 18)

_TAG_RE = re.compile(r"\{([^}]*)\}")
_REPEAT_RE = re.compile(r"([^\W\d_])\1{2,}")  # letters only, keeps "1000"
_SPACE_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_REL_RE = re.compile(r"(\d+)\s*(ngày|tuần|tháng|giờ|phút)\s*trước")
_REL_DAYS = {"phút": 0, "giờ": 0, "ngày": 1, "tuần": 7, "tháng": 30}


def parse_labels(raw: str) -> list[str]:
    """Parse ``{ASPECT#Sentiment};...`` into aspect#sentiment labels.

    The ``{OTHERS}`` tag (no aspect, no sentiment) and duplicates are dropped.
    """
    labels: list[str] = []
    for tag in _TAG_RE.findall(raw or ""):
        tag = tag.strip()
        if tag in LABEL_INDEX and tag not in labels:
            labels.append(tag)
    return labels


def to_multi_hot(label_lists: Iterable[Iterable[str]]) -> np.ndarray:
    """Convert lists of labels into a (n_samples, 30) 0/1 matrix in ``LABELS`` order."""
    rows = list(label_lists)
    y = np.zeros((len(rows), len(LABELS)), dtype=np.int8)
    for i, labels in enumerate(rows):
        for label in labels:
            y[i, LABEL_INDEX[label]] = 1
    return y


def from_multi_hot(y: np.ndarray) -> list[list[str]]:
    """Inverse of :func:`to_multi_hot`."""
    return [[LABELS[j] for j in np.flatnonzero(row)] for row in np.asarray(y)]


def normalize(text: str) -> str:
    """Unicode NFC, lowercase, strip URLs, shorten 3+ repeated characters, collapse spaces."""
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = _URL_RE.sub(" ", text)
    text = _REPEAT_RE.sub(r"\1", text)
    return _SPACE_RE.sub(" ", text).strip()


@lru_cache(maxsize=1)
def _tokenizer():  # pragma: no cover - thin import wrapper
    from pyvi import ViTokenizer

    return ViTokenizer


def segment(text: str) -> str:
    """Normalize then word-segment with pyvi (``thốt nốt`` -> ``thốt_nốt``).

    The same function must be used for training and serving PhoBERT.
    """
    return _tokenizer().tokenize(normalize(text))


def parse_date(raw: str, crawl_date: date = CRAWL_DATE) -> date | None:
    """Parse ``dd/mm/yyyy`` or relative Vietnamese dates (``3 tuần trước``)."""
    raw = str(raw).strip()
    m = _REL_RE.search(raw)
    if m:
        return crawl_date - timedelta(days=int(m.group(1)) * _REL_DAYS[m.group(2)])
    try:
        d, mth, y = (int(x) for x in raw.split("/"))
        return date(y, mth, d)
    except ValueError:
        return None
