import numpy as np
import pandas as pd

from voc.analytics import aspect_sentiment_counts, spike_alerts, weekly_counts, weekly_volume
from voc.serving import format_predictions
from voc.preprocess import LABEL_INDEX


def _mentions() -> pd.DataFrame:
    rows = []
    cid = 0
    for week in range(12):
        n = 20 if week == 11 else 2  # spike in the last week
        for _ in range(n):
            cid += 1
            rows.append({"comment_id": cid, "aspect": "BATTERY", "sentiment": "Negative",
                         "created": pd.Timestamp("2020-01-06") + pd.Timedelta(weeks=week)})
    rows.append({"comment_id": cid + 1, "aspect": "CAMERA", "sentiment": "Positive",
                 "created": pd.Timestamp("2020-01-06")})
    return pd.DataFrame(rows)


def test_aspect_sentiment_counts() -> None:
    tab = aspect_sentiment_counts(_mentions())
    assert tab.shape == (10, 3)
    assert tab.loc["BATTERY", "Negative"] == 2 * 11 + 20
    assert tab.loc["CAMERA", "Positive"] == 1


def test_spike_alert_detects_last_week_only() -> None:
    weekly = weekly_counts(_mentions())
    assert weekly["BATTERY"].iloc[-1] == 20
    alerts = spike_alerts(weekly)
    assert alerts["aspect"].tolist() == ["BATTERY"]
    assert alerts["week"].iloc[0] == pd.Timestamp("2020-03-23")


def test_spike_alert_on_rate_ignores_volume_growth() -> None:
    m = _mentions()
    weekly = weekly_counts(m)
    # Same spike in counts, but total volume grew 10x that week -> complaint rate is flat, no alert.
    volume = weekly_volume(m, weekly.index) * 0 + 4
    volume.iloc[-1] = 40
    assert spike_alerts(weekly, volume=volume).empty
    # With flat volume the rate spikes too.
    assert spike_alerts(weekly, volume=volume * 0 + 40)["aspect"].tolist() == ["BATTERY"]


def test_format_predictions_confidence_and_order() -> None:
    p = np.zeros((1, 30))
    p[0, LABEL_INDEX["CAMERA#Positive"]] = 0.7
    p[0, LABEL_INDEX["BATTERY#Negative"]] = 0.95
    p[0, LABEL_INDEX["BATTERY#Positive"]] = 0.6
    (preds,) = format_predictions(p, 0.5)
    assert [(a.aspect, a.sentiment) for a in preds] == [("BATTERY", "Negative"), ("CAMERA", "Positive")]
    assert preds[0].confidence == 0.95
