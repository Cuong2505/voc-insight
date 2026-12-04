"""Build the dashboard's SQLite database from UIT-ViSFD + cached model predictions.

Predictions for all 11,122 comments are computed once (``scripts/predict_dataset.py``) and stored in
``reports/dataset_predictions.csv.gz``; the dashboard only joins them with the public dataset, so it
does not need to run the model over the whole corpus at startup.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from voc.data import RAW_DIR, download_raw
from voc.preprocess import parse_date
from voc.store import connect, count_comments, insert_many

PREDICTIONS = Path("reports/dataset_predictions.csv.gz")


def load_dataset(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    path = raw_dir / "ViSFD.csv"
    if not path.exists():
        path = download_raw(raw_dir)
    return pd.read_csv(path)


def build_demo_db(db_path: str | Path, predictions: Path = PREDICTIONS, raw_dir: Path = RAW_DIR) -> int:
    """Create the database if it is empty; return the number of comments stored."""
    conn = connect(db_path)
    try:
        if count_comments(conn) > 0:
            return count_comments(conn)
        df = load_dataset(raw_dir)
        preds = pd.read_csv(predictions)
        grouped = {k: list(zip(g.aspect, g.sentiment, g.confidence))
                   for k, g in preds.groupby(preds["split"] + ":" + preds["index"].astype(str))}
        rows = []
        for r in df.itertuples(index=False):
            ext_id = f"{r.type}:{r.index}"
            rows.append({"text": r.comment, "aspects": grouped.get(ext_id, []), "source": "uit-visfd",
                         "ext_id": ext_id, "n_star": int(r.n_star), "created": parse_date(r.date_time),
                         "date_approx": "trước" in str(r.date_time)})
        insert_many(conn, rows)
        return count_comments(conn)
    finally:
        conn.close()
