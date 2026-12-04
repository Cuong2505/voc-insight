"""Run the deployed model (PhoBERT ONNX) over all UIT-ViSFD comments -> reports/dataset_predictions.csv.gz."""

from __future__ import annotations

import time

import pandas as pd

from voc.data import load_split
from voc.serving import OnnxABSA


def main() -> None:
    model = OnnxABSA()
    rows = []
    t0 = time.perf_counter()
    for split in ("train", "dev", "test"):
        df = load_split(split)
        for idx, preds in zip(df["index"], model.analyze(df["comment"].tolist())):
            rows += [{"split": split, "index": int(idx), "aspect": p.aspect, "sentiment": p.sentiment,
                      "confidence": p.confidence} for p in preds]
    out = pd.DataFrame(rows)
    out.to_csv("reports/dataset_predictions.csv.gz", index=False)
    print(f"{len(out)} predictions in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
