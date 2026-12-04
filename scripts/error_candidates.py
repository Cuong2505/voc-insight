"""List test comments the chosen model (PhoBERT) gets wrong, as raw material for reports/error_analysis.md.

Prints/writes each wrong comment with gold vs predicted labels and the type of each mistake:
missed aspect (FN), spurious aspect (FP) or wrong sentiment on a detected aspect.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from voc.data import load_split
from voc.metrics import decode
from voc.preprocess import from_multi_hot, to_multi_hot
from voc.report import REPORTS


def diff(gold: list[str], pred: list[str]) -> dict[str, list[str]]:
    g = dict(lab.split("#") for lab in gold)
    p = dict(lab.split("#") for lab in pred)
    return {
        "missed": [f"{a}#{s}" for a, s in g.items() if a not in p],
        "spurious": [f"{a}#{s}" for a, s in p.items() if a not in g],
        "wrong_sentiment": [f"{a}: {g[a]}->{p[a]}" for a in g if a in p and g[a] != p[a]],
    }


def main(out: str = "private/error_candidates.csv") -> None:
    test = load_split("test")
    pho = json.loads((REPORTS / "phobert_metrics.json").read_text(encoding="utf-8"))
    pred = decode(np.load(REPORTS / "phobert_test_proba.npy"), pho["best_epoch"]["threshold"], True)
    gold = to_multi_hot(test["labels"])
    rows = []
    for i in np.flatnonzero((pred != gold).any(axis=1)):
        d = diff(test["labels"].iloc[i], from_multi_hot(pred[i : i + 1])[0])
        rows.append({"row": int(i), "index": int(test["index"].iloc[i]), "n_star": int(test["n_star"].iloc[i]),
                     "comment": test["comment"].iloc[i], **{k: "; ".join(v) for k, v in d.items()}})
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False, encoding="utf-8")
    counts = {k: int((df[k] != "").sum()) for k in ("missed", "spurious", "wrong_sentiment")}
    print(f"{len(df)} of {len(test)} test comments have at least one error; comments with each error type: {counts}")


if __name__ == "__main__":
    main(*sys.argv[1:])
