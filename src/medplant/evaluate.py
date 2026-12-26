"""Evaluation: accuracy / top-5 / macro-F1, per-class report, confusion matrix, and robustness to
simulated drone altitude (down-sampling) levels.

  python -m medplant.evaluate --ckpt runs/mambavision_t/best.pt --split test --robustness
"""
from __future__ import annotations

import argparse
import contextlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import transforms as T

from .data import FixedDegrade, PlantDataset, build_transforms
from .inference import load_for_inference
from .utils import amp_settings, get_device, save_json


@torch.no_grad()
def predict(model, loader, device, amp_dtype=None):
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        ctx = torch.autocast(device.type, dtype=amp_dtype) if amp_dtype else contextlib.nullcontext()
        with ctx:
            out = model(x)
        logits.append(out.float().cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor, num_classes: int) -> dict:
    pred = logits.argmax(1)
    k = min(5, num_classes)
    topk = logits.topk(k, dim=1).indices
    return {
        "loss": float(F.cross_entropy(logits, labels)),
        "top1": float((pred == labels).float().mean()),
        "top5": float((topk == labels[:, None]).any(1).float().mean()),
        "macro_f1": float(f1_score(labels.numpy(), pred.numpy(), average="macro",
                                   labels=list(range(num_classes)), zero_division=0)),
    }


def plot_confusion(labels, preds, class_names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(labels, preds, labels=list(range(len(class_names))), normalize="true")
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(class_names)), class_names, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_loader(cfg, split, transform, batch_size=64):
    d = cfg["data"]
    ds = PlantDataset(d["manifest"], split, transform, root=d["root"])
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=d.get("num_workers", 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--robustness", action="store_true", help="also evaluate at simulated altitudes")
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 0.5, 0.25, 0.125])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = get_device()
    model, class_names, cfg = load_for_inference(args.ckpt, device)
    out_dir = Path(args.out or Path(args.ckpt).parent / f"eval_{args.split}")
    out_dir.mkdir(parents=True, exist_ok=True)
    amp_dtype, _ = amp_settings(cfg["train"].get("amp", "auto"), device)
    size = cfg["data"]["img_size"]

    loader = make_loader(cfg, args.split, build_transforms(size, train=False))
    logits, labels = predict(model, loader, device, amp_dtype)
    metrics = compute_metrics(logits, labels, len(class_names))
    save_json(metrics, out_dir / "metrics.json")
    preds = logits.argmax(1).numpy()
    report = classification_report(labels.numpy(), preds, labels=list(range(len(class_names))),
                                   target_names=class_names, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(out_dir / "per_class_report.csv")
    plot_confusion(labels.numpy(), preds, class_names, out_dir / "confusion_matrix.png")
    print(metrics)

    if args.robustness:
        rows = []
        for s in args.scales:
            tf = T.Compose([FixedDegrade(s), build_transforms(size, train=False)])
            lg, lb = predict(model, make_loader(cfg, args.split, tf), device, amp_dtype)
            rows.append({"scale": s, **compute_metrics(lg, lb, len(class_names))})
            print(rows[-1])
        pd.DataFrame(rows).to_csv(out_dir / "robustness.csv", index=False)


if __name__ == "__main__":
    main()
