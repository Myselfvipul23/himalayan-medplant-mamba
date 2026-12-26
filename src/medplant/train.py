"""Train / fine-tune a classifier.

  python -m medplant.train --config configs/convnext_tiny.yaml
  python -m medplant.train --config configs/mambavision_t.yaml --set train.epochs=10 data.num_workers=2
"""
from __future__ import annotations

import argparse
import contextlib
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# AMD GPU (DirectML) Support
try:
    import torch_directml
    HAS_DIRECTML = True
except ImportError:
    HAS_DIRECTML = False

from .config import load_config
from .data import PlantDataset, build_transforms, make_balanced_sampler
from .evaluate import compute_metrics, predict
from .models import build_model
from .utils import amp_settings, get_device, load_species_file, save_json, seed_everything


def build_optimizer(model, tcfg):
    head_ids = {id(p) for p in model.head_parameters()}
    groups = {(h, d): [] for h in (False, True) for d in (False, True)}  # (is_head, decay)
    for name, p in model.named_parameters():
        no_decay = p.ndim <= 1 or name.endswith(".bias") or "A_log" in name or name.endswith(".D")
        groups[(id(p) in head_ids, not no_decay)].append(p)
    param_groups = []
    for (is_head, decay), params in groups.items():
        if params:
            param_groups.append({
                "params": params,
                "lr": tcfg["lr"] * (tcfg["head_lr_mult"] if is_head else 1.0),
                "weight_decay": tcfg["weight_decay"] if decay else 0.0,
            })
    return torch.optim.AdamW(param_groups)


def cosine_with_warmup(total_steps: int, warmup_steps: int, min_ratio: float = 0.01):
    def fn(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))
    return fn


def set_backbone_trainable(model, trainable: bool):
    head_ids = {id(p) for p in model.head_parameters()}
    for p in model.parameters():
        if id(p) not in head_ids:
            p.requires_grad = trainable


def run_training(cfg: dict) -> dict:
    seed_everything(cfg["seed"])
    
    # Check for AMD GPU (DirectML)
    if HAS_DIRECTML:
        device = torch_directml.device()
        print(f"Using AMD GPU via DirectML: {device}")
    else:
        device = get_device()
        print(f"Using device: {device}")

    d, m, t = cfg["data"], cfg["model"], cfg["train"]
    species, _ = load_species_file(d["species_file"])
    class_names = [s["name"] for s in species]
    out_dir = Path(t["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = PlantDataset(d["manifest"], "train", build_transforms(d["img_size"], True, d["drone_sim_p"]), d["root"])
    val_ds = PlantDataset(d["manifest"], "val", build_transforms(d["img_size"], False), d["root"])
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError("Empty train/val split. Run scripts/download_inat.py then scripts/make_splits.py")
    sampler = make_balanced_sampler(train_ds.labels, len(class_names)) if d.get("balanced_sampler") else None
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=t["batch_size"], sampler=sampler, shuffle=sampler is None,
                              num_workers=d["num_workers"], pin_memory=pin, drop_last=len(train_ds) >= 2 * t["batch_size"])
    val_loader = DataLoader(val_ds, batch_size=t["batch_size"] * 2, shuffle=False, num_workers=d["num_workers"], pin_memory=pin)

    model = build_model(m["name"], len(class_names), pretrained=m.get("pretrained", True),
                        drop_path=m.get("drop_path", 0.0), img_size=d["img_size"], **m.get("kwargs", {})).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"model={m['name']} params={n_params:.2f}M device={device} train={len(train_ds)} val={len(val_ds)}")

    optimizer = build_optimizer(model, t)
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, cosine_with_warmup(t["epochs"] * steps_per_epoch, int(t["warmup_epochs"] * steps_per_epoch)))
    criterion = nn.CrossEntropyLoss(label_smoothing=t["label_smoothing"])
    
    # Disable AMP/Scaler for DirectML as it's CUDA specific
    if HAS_DIRECTML:
        amp_dtype, use_scaler = None, False
    else:
        amp_dtype, use_scaler = amp_settings(t["amp"], device)
        
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    best_f1, bad_epochs, history = -1.0, 0, []
    for epoch in range(t["epochs"]):
        if t["head_only_epochs"] > 0:
            set_backbone_trainable(model, epoch >= t["head_only_epochs"])
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for x, y in tqdm(train_loader, desc=f"epoch {epoch + 1}/{t['epochs']}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            ctx = torch.autocast(device.type, dtype=amp_dtype) if amp_dtype else contextlib.nullcontext()
            with ctx:
                loss = criterion(model(x), y)
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
                optimizer.step()
            scheduler.step()
            run_loss += loss.item() * len(y)
            n += len(y)

        logits, labels = predict(model, val_loader, device, amp_dtype)
        val = compute_metrics(logits, labels, len(class_names))
        row = {"epoch": epoch + 1, "train_loss": run_loss / n, **{f"val_{k}": v for k, v in val.items()},
               "sec": time.time() - t0}
        history.append(row)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})

        if val["macro_f1"] > best_f1:
            best_f1, bad_epochs = val["macro_f1"], 0
            torch.save({"state_dict": model.state_dict(), "class_names": class_names, "cfg": cfg,
                        "epoch": epoch + 1, "val": val}, out_dir / "best.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= t["patience"]:
                print(f"early stopping at epoch {epoch + 1}")
                break

    save_json(history, out_dir / "history.json")
    return {"best_val_macro_f1": best_f1, "output_dir": str(out_dir), "params_m": n_params}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides like train.epochs=5")
    args = ap.parse_args()
    print(run_training(load_config(args.config, args.set)))


if __name__ == "__main__":
    main()