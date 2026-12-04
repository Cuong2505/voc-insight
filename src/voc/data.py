"""Download UIT-ViSFD from Hugging Face and split it into train/dev/test CSV files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ID = "visolex/ViSFD"
FILENAME = "ViSFD.csv"
SPLITS = ("train", "dev", "test")
EXPECTED_SIZES = {"train": 7786, "dev": 1112, "test": 2224}
RAW_DIR = Path("data/raw")


def download_raw(raw_dir: Path = RAW_DIR) -> Path:
    """Download the full ViSFD CSV into ``raw_dir`` and return its path."""
    from huggingface_hub import hf_hub_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(REPO_ID, FILENAME, repo_type="dataset", local_dir=raw_dir)
    return Path(path)


def split_frame(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split the combined frame by its ``type`` column into train/dev/test frames."""
    unknown = set(df["type"].unique()) - set(SPLITS)
    if unknown:
        raise ValueError(f"Unexpected split names: {sorted(unknown)}")
    return {
        name: df[df["type"] == name].drop(columns=["dataset", "type"]).reset_index(drop=True)
        for name in SPLITS
    }


def prepare(raw_dir: Path = RAW_DIR) -> dict[str, int]:
    """Download the dataset, write one CSV per split and return the split sizes."""
    df = pd.read_csv(download_raw(raw_dir))
    sizes: dict[str, int] = {}
    for name, part in split_frame(df).items():
        part.to_csv(raw_dir / f"{name}.csv", index=False, encoding="utf-8")
        sizes[name] = len(part)
    return sizes


def load_split(name: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load one split with a parsed ``labels`` column (list of ``aspect#sentiment``)."""
    from voc.preprocess import parse_labels

    if name not in SPLITS:
        raise ValueError(f"Unknown split {name!r}; expected one of {SPLITS}")
    df = pd.read_csv(raw_dir / f"{name}.csv")
    df["labels"] = df["label"].map(parse_labels)
    return df
