from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler


class PlantDataset(Dataset):
    """Reads a manifest CSV with columns: path,label,split,... (paths relative to `root`)."""

    def __init__(self, manifest: str | Path, split: str | None, transform=None, root: str | Path = "data"):
        df = pd.read_csv(manifest)
        if split is not None:
            df = df[df["split"] == split]
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.transform = transform
        self.paths = self.df["path"].tolist()
        self.labels = self.df["label"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        img = Image.open(self.root / self.paths[i]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[i]


def make_balanced_sampler(labels, num_classes: int | None = None) -> WeightedRandomSampler:
    labels = np.asarray(labels)
    n = num_classes or int(labels.max()) + 1
    counts = np.bincount(labels, minlength=n).astype(np.float64)
    weights = 1.0 / np.maximum(counts[labels], 1.0)
    return WeightedRandomSampler(torch.as_tensor(weights), num_samples=len(labels), replacement=True)
