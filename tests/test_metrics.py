import numpy as np
import pytest

from voc.metrics import decode, evaluate, f1_from_counts, per_aspect_f1
from voc.preprocess import LABEL_INDEX, to_multi_hot


def test_f1_from_counts() -> None:
    assert f1_from_counts(0, 0, 0) == 1.0
    assert f1_from_counts(1, 1, 0) == pytest.approx(2 / 3)
    assert f1_from_counts(0, 3, 2) == 0.0


def test_perfect_prediction_scores_one() -> None:
    y = to_multi_hot([["BATTERY#Positive", "PRICE#Neutral"], ["CAMERA#Negative"]])
    assert all(v == 1.0 for v in evaluate(y, y).values())


def test_wrong_sentiment_keeps_detection() -> None:
    gold = to_multi_hot([["BATTERY#Positive"]])
    pred = to_multi_hot([["BATTERY#Negative"]])
    battery = per_aspect_f1(gold, pred)["BATTERY"]
    assert battery["detection"] == 1.0
    assert battery["sentiment"] == 0.0


def test_evaluate_hand_computed() -> None:
    gold = to_multi_hot([["BATTERY#Positive", "CAMERA#Negative"], ["BATTERY#Negative"]])
    pred = to_multi_hot([["BATTERY#Positive"], ["BATTERY#Negative", "SCREEN#Positive"]])
    m = evaluate(gold, pred)
    # pooled: TP=2, FP=1, FN=1 -> 4/6
    assert m["micro_f1"] == pytest.approx(4 / 6)
    # aspects: BATTERY 1, CAMERA 0 (FN), SCREEN 0 (FP), other 7 aspects 1 -> 8/10
    assert m["aspect_sentiment_macro_f1"] == pytest.approx(0.8)


def test_shape_check() -> None:
    with pytest.raises(ValueError):
        evaluate(np.zeros((2, 30)), np.zeros((2, 29)))


def test_decode_one_sentiment_per_aspect() -> None:
    proba = np.zeros((1, 30))
    proba[0, LABEL_INDEX["BATTERY#Positive"]] = 0.9
    proba[0, LABEL_INDEX["BATTERY#Negative"]] = 0.6
    assert decode(proba, 0.5).sum() == 2
    pred = decode(proba, 0.5, one_sentiment_per_aspect=True)
    assert pred.sum() == 1 and pred[0, LABEL_INDEX["BATTERY#Positive"]] == 1
