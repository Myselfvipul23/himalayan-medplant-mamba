#!/usr/bin/env python
"""Add a leakage-free `split` column (train/val/test) to data/manifest.csv.

  python scripts/make_splits.py --manifest data/manifest.csv --group-by obs_id   # default
  python scripts/make_splits.py --manifest data/manifest.csv --group-by cell     # spatial hold-out (harder, more honest)
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from medplant.data.splits import assign_splits, leakage_report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--group-by", default="obs_id", choices=["obs_id", "cell"])
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    df["split"] = assign_splits(df, args.val_frac, args.test_frac, args.seed, args.group_by)
    rep = leakage_report(df, "split", "cell" if args.group_by == "cell" else "obs_id")
    assert rep["leaking_groups"] == 0, "group leakage detected"
    df.to_csv(args.manifest, index=False)
    rep["counts"].to_csv(Path(args.manifest).parent / "split_summary.csv")
    print(rep["counts"].to_string())
    missing = rep["counts"][(rep["counts"].get("train", 0) == 0) | (rep["counts"].get("test", 0) == 0)]
    if len(missing):
        print("[WARN] classes missing from train or test (too few groups):", list(missing.index))


if __name__ == "__main__":
    main()
