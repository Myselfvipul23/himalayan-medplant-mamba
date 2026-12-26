"""Leakage-aware train/val/test splitting.

Photos from the same iNaturalist observation (or, with group_by="cell", the same ~0.5 degree map
cell) never straddle splits. A random per-image split would inflate accuracy because near-duplicate
photos of one plant end up in both train and test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def assign_splits(df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15,
                  seed: int = 42, group_by: str = "obs_id") -> pd.Series:
    rng = np.random.default_rng(seed)
    group_col = "cell" if group_by == "cell" else "obs_id"
    split = pd.Series("train", index=df.index, dtype=object)

    def assign(sub: pd.DataFrame) -> None:
        groups = np.array(sub[group_col].unique(), dtype=object)
        rng.shuffle(groups)
        sizes = sub.groupby(group_col).size()
        n, cum = len(sub), 0
        for g in groups:
            f = cum / n
            s = "test" if f < test_frac else ("val" if f < test_frac + val_frac else "train")
            split.loc[sub.index[sub[group_col] == g]] = s
            cum += int(sizes[g])

    if group_by == "cell":
        assign(df)  # global assignment so a cell is in one split for every species
    else:
        for _, sub in df.groupby("label"):  # stratified by species
            assign(sub)
    return split


def leakage_report(df: pd.DataFrame, split_col: str = "split", group_col: str = "obs_id") -> dict:
    """Return how many groups appear in more than one split (should be 0) and per-class counts."""
    n_splits_per_group = df.groupby(group_col)[split_col].nunique()
    counts = df.pivot_table(index="label", columns=split_col, values="path", aggfunc="count", fill_value=0)
    return {"leaking_groups": int((n_splits_per_group > 1).sum()), "counts": counts}
