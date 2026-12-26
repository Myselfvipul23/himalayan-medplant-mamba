import pandas as pd
import numpy as np

df = pd.read_csv("data/manifest.csv")
m = df["obs_id"].str.extract(r"^(.*)_(?:aug|orig)_?(\d+)$")
df["species_key"] = m[0]
df["idx"] = m[1].astype(int)
df["is_orig"] = df["obs_id"].str.contains("_orig_")

aug_per_orig = df.groupby("species_key").apply(
    lambda g: max(1, round((~g["is_orig"]).sum() / max(1, g["is_orig"].sum())))
).to_dict()

df["bucket"] = np.where(
    df["is_orig"],
    df["idx"],
    df["idx"] // df["species_key"].map(aug_per_orig)
)
df["group_id"] = df["species_key"] + "__src" + df["bucket"].astype(str)

rng = np.random.default_rng(42)
split_map = {}
for sp, g in df.groupby("species_key"):
    groups = sorted(g["group_id"].unique())
    rng.shuffle(groups)
    n = len(groups)
    n_val = max(1, round(n * 0.15))
    n_test = max(1, round(n * 0.15))
    n_train = n - n_val - n_test
    for i, grp in enumerate(groups):
        split_map[grp] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")

df["split"] = df["group_id"].map(split_map)

leak = (df.groupby("group_id")["split"].nunique() > 1).sum()
print("Leaking groups:", leak)
print(df["split"].value_counts())
df.to_csv("data/manifest.csv", index=False)
print("Saved data/manifest.csv")