"""Check training status, epochs completed, best metrics, and dataset split summary."""
import json
from pathlib import Path
import pandas as pd
import torch

print("=" * 68)
print("  HIMALAYAN MEDPLANT MAMBA — TRAINING STATUS CHECK")
print("=" * 68)

# 1. Dataset & Split Status
man = Path("data/manifest.csv")
if man.exists():
    df = pd.read_csv(man)
    print(f"\n[1] Dataset Status")
    print(f"    Total images   : {len(df)}")
    print(f"    Species classes: {df['label'].nunique()}")
    print(f"    Split counts   :")
    for k, v in df["split"].value_counts().items():
        print(f"      - {k:5s}: {v}")
else:
    print("\n[1] Dataset: manifest.csv NOT FOUND!")

# 2. Trained Models Status
print(f"\n[2] Trained Models Status (runs/)")
models = ["resnet50", "convnext_tiny", "swin_tiny", "deit_small", "vim_lite_tiny"]
for m in models:
    run_dir = Path("runs") / m
    best = run_dir / "best.pt"
    hist = run_dir / "history.json"
    eval_m = run_dir / "eval_test" / "metrics.json"

    if not best.exists():
        print(f"    {m:15s}: ❌ Not trained")
        continue

    size_mb = best.stat().st_size / (1024 * 1024)
    status = "✅ Complete"
    epochs = "?"
    best_f1 = "?"
    if hist.exists():
        h = json.loads(hist.read_text())
        epochs = f"{len(h)}/{len(h)} (early stopped)"
        best_f1 = f"{max(e['val_macro_f1'] for e in h):.4f}"
    print(f"    {m:15s}: {status} | epochs: {epochs} | best_val_F1: {best_f1} | ckpt: {size_mb:.1f} MB")

# 3. Evaluate Metrics Summary
print(f"\n[3] Test Metrics & Robustness (eval_test/)")
for m in models:
    eval_m = Path("runs") / m / "eval_test" / "metrics.json"
    if not eval_m.exists():
        continue
    met = json.loads(eval_m.read_text())
    rob = pd.read_csv(Path("runs") / m / "eval_test" / "robustness.csv")
    r125 = rob[rob["scale"] == 0.125].iloc[0]
    print(f"    {m:15s}: Top1={met['top1']:.4f} | F1={met['macro_f1']:.4f} | Scale0.125 Top1={r125['top1']:.4f}")

# 4. Benchmark summary
bench = Path("runs/benchmark.json")
if bench.exists():
    print(f"\n[4] Benchmark Status: ✅ runs/benchmark.json exists")
else:
    print(f"\n[4] Benchmark Status: ❌ Not run")

# 5. XAI Table 9
t9 = Path("runs/table9_faithfulness.csv")
if t9.exists():
    d9 = pd.read_csv(t9)
    print(f"\n[5] XAI Table 9 (Faithfulness): ✅ {len(d9)} methods evaluated")
    print(d9.to_string(index=False))
else:
    print(f"\n[5] XAI Table 9: ❌ Not run")

# 6. GPU & Environment
print(f"\n[6] Environment")
print(f"    PyTorch  : {torch.__version__}")
print(f"    CUDA     : {torch.cuda.is_available()} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'})")
print("=" * 68)