"""Loading, de-duplicating and splitting the Fake Reviews Dataset.

Split protocol (from the proposal):
  * Two categories are held out entirely as an "unfamiliar category" test set.
  * The remaining eight categories are split 70/15/15 into train/val/test,
    stratified on (category, label) so label and category proportions are preserved.
  * Duplicate checks happen *before* splitting so no text appears in two splits.
"""
from __future__ import annotations

import json
import re
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

SPLITS = ("train", "val", "test", "heldout")


def download_dataset(force: bool = False) -> None:
    """Download the Fake Reviews Dataset CSV from OSF unless it already exists (or force is set)."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if config.RAW_CSV.exists() and not force:
        return
    print(f"Downloading dataset from {config.DATASET_URL} ...")
    urllib.request.urlretrieve(config.DATASET_URL, config.RAW_CSV)


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def load_raw() -> pd.DataFrame:
    """Load the raw dataset with normalised text and a 0/1 label column y (1 = computer-generated)."""
    download_dataset()
    df = pd.read_csv(config.RAW_CSV)
    df = df.rename(columns={"text_": "text"})
    df["text"] = df["text"].fillna("").map(_normalise)
    df["y"] = df["label"].map(config.LABEL_MAP).astype(int)
    return df[["category", "rating", "label", "y", "text"]]


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove empty texts, texts that appear with conflicting labels, and exact duplicates."""
    stats = {"raw_rows": int(len(df))}
    df = df[df["text"].str.len() > 0].copy()
    stats["empty_removed"] = stats["raw_rows"] - int(len(df))

    key = df["text"].str.lower()
    n_labels = df.groupby(key)["y"].transform("nunique")
    conflict = n_labels > 1
    stats["conflicting_label_rows_removed"] = int(conflict.sum())
    df = df[~conflict]

    before = len(df)
    df = df.loc[~df["text"].str.lower().duplicated(keep="first")]
    stats["exact_duplicates_removed"] = int(before - len(df))
    stats["rows_after_dedup"] = int(len(df))
    return df.reset_index(drop=True), stats


def make_splits(seed: int = config.SPLIT_SEED) -> dict:
    """De-duplicate, hold out the test-only categories and split the rest 70/15/15 stratified by category and label.

    Writes the splits and split_info.json to data/splits/ and returns the split statistics."""
    df, stats = deduplicate(load_raw())
    heldout_mask = df["category"].isin(config.HELDOUT_CATEGORIES)
    heldout = df[heldout_mask]
    pool = df[~heldout_mask]

    strat = pool["category"] + "|" + pool["label"]
    train, temp = train_test_split(pool, test_size=0.30, stratify=strat, random_state=seed)
    strat_temp = temp["category"] + "|" + temp["label"]
    val, test = train_test_split(temp, test_size=0.50, stratify=strat_temp, random_state=seed)

    config.SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    parts = {"train": train, "val": val, "test": test, "heldout": heldout}
    info = {"dedup": stats, "heldout_categories": list(config.HELDOUT_CATEGORIES), "seed": seed, "splits": {}}
    for name, part in parts.items():
        part = part.reset_index(drop=True)
        part.to_csv(config.SPLIT_DIR / f"{name}.csv", index=False)
        info["splits"][name] = {
            "rows": int(len(part)),
            "label_counts": part["label"].value_counts().to_dict(),
            "category_counts": part["category"].value_counts().to_dict(),
        }
    with open(config.SPLIT_DIR / "split_info.json", "w") as f:
        json.dump(info, f, indent=2)
    return info


def load_splits() -> dict[str, pd.DataFrame]:
    """Load the train/val/test/held-out splits from data/splits/, creating them first if missing."""
    if not (config.SPLIT_DIR / "train.csv").exists():
        make_splits()
    out = {}
    for name in SPLITS:
        d = pd.read_csv(config.SPLIT_DIR / f"{name}.csv", keep_default_na=False)
        d["text"] = d["text"].astype(str)
        out[name] = d
    return out
