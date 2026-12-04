import pandas as pd
import pytest

from voc.data import split_frame


def _frame(types: list[str]) -> pd.DataFrame:
    n = len(types)
    return pd.DataFrame(
        {
            "dataset": ["UIT-ViSFD"] * n,
            "type": types,
            "index": range(n),
            "comment": ["x"] * n,
            "n_star": [5] * n,
            "date_time": ["14/09/2019"] * n,
            "label": ["{GENERAL#Positive};"] * n,
        }
    )


def test_split_frame_sizes_and_columns() -> None:
    parts = split_frame(_frame(["train", "train", "dev", "test"]))
    assert {k: len(v) for k, v in parts.items()} == {"train": 2, "dev": 1, "test": 1}
    assert "type" not in parts["train"].columns


def test_split_frame_rejects_unknown_split() -> None:
    with pytest.raises(ValueError):
        split_frame(_frame(["train", "valid"]))
