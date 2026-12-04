import json

import pytest

from voc.models.gemini import labels_to_proba, validate_response
from voc.preprocess import LABEL_INDEX


def _resp(results: list[dict]) -> str:
    return json.dumps({"results": results})


def test_validate_response_ok_and_dedup() -> None:
    text = _resp([
        {"id": 1, "aspects": [{"aspect": "BATTERY", "sentiment": "Positive"},
                              {"aspect": "BATTERY", "sentiment": "Negative"}]},
        {"id": 2, "aspects": []},
    ])
    assert validate_response(text, [1, 2]) == {1: ["BATTERY#Positive"], 2: []}


@pytest.mark.parametrize("text", [
    "not json",
    _resp([{"id": 1, "aspects": [{"aspect": "SOUND", "sentiment": "Positive"}]}]),
    _resp([{"id": 1, "aspects": [{"aspect": "BATTERY", "sentiment": "Good"}]}]),
    _resp([{"id": 2, "aspects": []}]),
])
def test_validate_response_rejects(text: str) -> None:
    with pytest.raises(ValueError):
        validate_response(text, [1])


def test_labels_to_proba() -> None:
    p = labels_to_proba([["PRICE#Neutral"], []])
    assert p.shape == (2, 30) and p.sum() == 1 and p[0, LABEL_INDEX["PRICE#Neutral"]] == 1
