from datetime import date

import numpy as np

from voc.preprocess import (
    LABELS,
    from_multi_hot,
    normalize,
    parse_date,
    parse_labels,
    segment,
    to_multi_hot,
)


def test_labels_space() -> None:
    assert len(LABELS) == 30
    assert "SER&ACC#Neutral" in LABELS


def test_parse_labels_drops_others_and_duplicates() -> None:
    raw = "{BATTERY#Negative};{GENERAL#Positive};{OTHERS};{BATTERY#Negative};"
    assert parse_labels(raw) == ["BATTERY#Negative", "GENERAL#Positive"]
    assert parse_labels("{OTHERS};") == []


def test_multi_hot_roundtrip() -> None:
    labels = [["CAMERA#Positive"], [], ["PRICE#Neutral", "SCREEN#Negative"]]
    y = to_multi_hot(labels)
    assert y.shape == (3, 30)
    assert y.sum() == 3
    assert [sorted(x) for x in from_multi_hot(y)] == [sorted(x) for x in labels]
    assert np.array_equal(to_multi_hot(from_multi_hot(y)), y)


def test_normalize() -> None:
    assert normalize("  Máy ĐẸPPPP   lắm  ") == "máy đẹp lắm"
    assert normalize("giá 1000k") == "giá 1000k"
    assert "http" not in normalize("xem https://abc.vn nhé")


def test_segment_joins_compound_words() -> None:
    assert "ổn_định" in segment("Sóng ổn định")


def test_parse_date() -> None:
    assert parse_date("14/09/2019") == date(2019, 9, 14)
    assert parse_date("9/3/2020") == date(2020, 3, 9)
    assert parse_date("2 tuần trước") == date(2020, 8, 4)
    assert parse_date("không rõ") is None
