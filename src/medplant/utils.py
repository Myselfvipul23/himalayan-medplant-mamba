from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_settings(mode: str, device: torch.device):
    """Return (autocast dtype or None, needs_grad_scaler)."""
    if device.type != "cuda" or mode == "none":
        return None, False
    if mode in ("auto", "bf16") and torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def load_species_file(path: str | Path):
    """Return (species list sorted by id, region dict)."""
    with open(path) as f:
        data = yaml.safe_load(f)
    species = sorted(data["species"], key=lambda s: s["id"])
    if [s["id"] for s in species] != list(range(len(species))):
        raise ValueError("species ids must be consecutive integers starting at 0")
    return species, data.get("region", {})


def slugify(name: str) -> str:
    return name.lower().replace(" ", "_").replace(".", "")


def save_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
