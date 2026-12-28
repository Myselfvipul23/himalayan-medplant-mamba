"""Evaluate 4-model ensemble on test split: top-1 acc, per-class acc, confusion matrix."""
import json
import csv
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from collections import defaultdict

from medplant.inference import load_for_inference
from medplant.data.transforms import build_transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CKPTS = {
    "resnet50": "runs/resnet50/best.pt",
    "convnext_tiny": "runs/convnext_tiny/best.pt",
    "swin_tiny": "runs/swin_tiny/best.pt",
    "deit_small": "runs/deit_small/best.pt",
}

models = {}
class_names = None
for name, path in CKPTS.items():
    m, cn, cfg = load_for_inference(path, device)
    m.eval()
    models[name] = m
    class_names = cn
print(f"Loaded {len(models)} models, {len(class_names)} classes")

SIZE = 224
tf = build_transforms(SIZE, train=False)

DATA_ROOT = Path("data")
rows = []
with open(DATA_ROOT / "manifest.csv", newline="") as f:
    for r in csv.DictReader(f):
        if r["split"] == "test":
            rows.append(r)
print(f"Test images: {len(rows)}")

y_true, y_pred = [], []
per_model_correct = defaultdict(int)

for i, r in enumerate(rows):
    img = Image.open(DATA_ROOT / r["path"]).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = []
        for name, m in models.items():
            p = F.softmax(m(x), dim=1)
            probs.append(p)
            if p.argmax(1).item() == int(r["label"]):
                per_model_correct[name] += 1
        pred = torch.stack(probs).mean(dim=0)[0].argmax().item()
    y_true.append(int(r["label"]))
    y_pred.append(pred)
    if (i + 1) % 50 == 0:
        print(f"  {i+1}/{len(rows)} done")

y_true, y_pred = np.array(y_true), np.array(y_pred)
acc = (y_true == y_pred).mean()
print(f"\n=== ENSEMBLE TEST RESULTS ===")
print(f"Top-1 Accuracy: {acc*100:.2f}%  ({(y_true==y_pred).sum()}/{len(y_true)})")
print("\n--- Individual model accuracies ---")
for name, c in per_model_correct.items():
    print(f"  {name:15s}: {c/len(y_true)*100:.2f}%")

n_classes = len(class_names)
cm = np.zeros((n_classes, n_classes), dtype=int)
for t, p in zip(y_true, y_pred):
    cm[t, p] += 1

print("\n--- Per-class accuracy (ensemble) ---")
for i, cname in enumerate(class_names):
    total = cm[i].sum()
    print(f"  {cname:45s} {cm[i,i]}/{total}  ({cm[i,i]/total*100 if total else 0:.1f}%)")

out_dir = Path("runs/ensemble_eval")
out_dir.mkdir(parents=True, exist_ok=True)
np.save(out_dir / "confusion_matrix.npy", cm)
with open(out_dir / "per_class.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["class", "correct", "total", "accuracy"])
    for i, cname in enumerate(class_names):
        total = cm[i].sum()
        w.writerow([cname, cm[i,i], total, cm[i,i]/total if total else 0])
with open(out_dir / "summary.json", "w") as f:
    json.dump({"ensemble_top1": float(acc), "n_test": int(len(y_true)),
               "individual": {k: v/len(y_true) for k, v in per_model_correct.items()}}, f, indent=2)
print(f"\nSaved: {out_dir}/confusion_matrix.npy, per_class.csv, summary.json")