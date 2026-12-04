"""Aggregations for the dashboard: aspect × sentiment counts, trends and complaint-spike alerts."""

from __future__ import annotations

import pandas as pd

from voc.preprocess import ASPECTS, SENTIMENTS


def aspect_sentiment_counts(mentions: pd.DataFrame) -> pd.DataFrame:
    """Pivot of mention counts: rows = aspects, columns = sentiments."""
    tab = mentions.pivot_table(index="aspect", columns="sentiment", values="comment_id", aggfunc="count",
                               fill_value=0)
    return tab.reindex(index=list(ASPECTS), columns=list(SENTIMENTS), fill_value=0)


def weekly_counts(mentions: pd.DataFrame, sentiment: str = "Negative") -> pd.DataFrame:
    """Weekly mention counts per aspect for one sentiment (rows = week start, columns = aspects)."""
    m = mentions[mentions["sentiment"] == sentiment].dropna(subset=["created"])
    if m.empty:
        return pd.DataFrame(columns=list(ASPECTS))
    tab = (m.set_index("created").groupby("aspect").resample("W-MON", label="left", closed="left")
           .size().unstack(0, fill_value=0))
    return tab.reindex(columns=list(ASPECTS), fill_value=0).fillna(0).astype(int)


def negative_share(mentions: pd.DataFrame, freq: str = "MS") -> pd.DataFrame:
    """Share of Negative mentions per aspect and period (0..1)."""
    m = mentions.dropna(subset=["created"]).copy()
    m["neg"] = (m["sentiment"] == "Negative").astype(int)
    g = m.set_index("created").groupby("aspect").resample(freq)["neg"].mean().unstack(0)
    return g.reindex(columns=list(ASPECTS))


def spike_alerts(weekly: pd.DataFrame, window: int = 8, z: float = 2.0, min_count: int = 5) -> pd.DataFrame:
    """Flag weeks where an aspect's complaints exceed mean + z·std of the previous ``window`` weeks.

    Also requires at least ``min_count`` complaints and growth over the baseline mean, so that
    noise on tiny counts is not reported. Returns rows: week, aspect, count, baseline, threshold.
    """
    rows = []
    for aspect in weekly.columns:
        s = weekly[aspect].astype(float)
        prev = s.shift(1).rolling(window, min_periods=window)
        mean, std = prev.mean(), prev.std(ddof=0)
        thr = mean + z * std.clip(lower=1.0)
        hit = (s > thr) & (s >= min_count)
        for week in s.index[hit.fillna(False)]:
            rows.append({"week": week, "aspect": aspect, "count": int(s[week]),
                         "baseline": round(float(mean[week]), 1), "threshold": round(float(thr[week]), 1)})
    return pd.DataFrame(rows, columns=["week", "aspect", "count", "baseline", "threshold"])
