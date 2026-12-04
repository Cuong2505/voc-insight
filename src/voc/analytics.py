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


def weekly_volume(mentions: pd.DataFrame, index: pd.Index | None = None) -> pd.Series:
    """Number of distinct comments per week (same week boundaries as :func:`weekly_counts`)."""
    c = mentions.dropna(subset=["created"]).drop_duplicates("comment_id").set_index("created")
    vol = c.resample("W-MON", label="left", closed="left").size()
    return vol.reindex(index, fill_value=0) if index is not None else vol


def spike_alerts(weekly: pd.DataFrame, volume: pd.Series | None = None, window: int = 8, z: float = 3.0,
                 min_count: int = 5) -> pd.DataFrame:
    """Flag weeks where an aspect's complaints jump above their recent level.

    The signal is the weekly complaint count, or, when ``volume`` (comments per week) is given, the complaint
    rate = complaints / comments, which removes the effect of a growing comment volume. A week is flagged
    when the signal exceeds mean + z·std of the previous ``window`` weeks (std floored to avoid alerts on
    flat series) and the raw count is at least ``min_count``.
    Returns rows: week, aspect, count, value, baseline, threshold (value/baseline/threshold are rates if
    ``volume`` is given, otherwise counts).
    """
    signal = weekly.astype(float)
    floor = 1.0
    if volume is not None:
        signal = signal.div(volume.reindex(weekly.index).clip(lower=1), axis=0)
        floor = 0.02
    rows = []
    for aspect in weekly.columns:
        s = signal[aspect]
        prev = s.shift(1).rolling(window, min_periods=window)
        mean, std = prev.mean(), prev.std(ddof=0)
        thr = mean + z * std.clip(lower=floor)
        hit = (s > thr) & (weekly[aspect] >= min_count)
        for week in s.index[hit.fillna(False)]:
            rows.append({"week": week, "aspect": aspect, "count": int(weekly.at[week, aspect]),
                         "value": round(float(s[week]), 3), "baseline": round(float(mean[week]), 3),
                         "threshold": round(float(thr[week]), 3)})
    return pd.DataFrame(rows, columns=["week", "aspect", "count", "value", "baseline", "threshold"])
