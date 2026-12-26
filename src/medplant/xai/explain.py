"""Explain one prediction with several methods and score them.

  python -m medplant.xai.explain --ckpt runs/mambavision_t/best.pt --image leaf.jpg --ig --out explain.png
"""
from __future__ import annotations

import argparse

import torch
from PIL import Image

from ..data import build_transforms
from ..inference import load_for_inference
from .cam import CAM_METHODS, compute_cam, upsample_cam
from .metrics import deletion_insertion
from .visualize import explanation_figure
from ..data import denormalize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--target", type=int, default=None, help="class id (default: predicted class)")
    ap.add_argument("--ig", action="store_true", help="also run Integrated Gradients (needs captum)")
    ap.add_argument("--out", default="explain.png")
    args = ap.parse_args()

    model, class_names, cfg = load_for_inference(args.ckpt)
    device = next(model.parameters()).device
    size = cfg["data"]["img_size"]
    x = build_transforms(size, train=False)(Image.open(args.image).convert("RGB")).unsqueeze(0).to(device)
    rgb = (denormalize(x)[0].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")

    tgt = None if args.target is None else torch.tensor([args.target], device=device)
    maps, scores = {}, {}
    for method in CAM_METHODS:
        cam, probs, t = compute_cam(model, x, tgt, method)
        tgt = t  # keep the same class for all methods
        maps[method] = upsample_cam(cam, x.shape[-2:])[0].cpu()
    if args.ig:
        from .attribution import integrated_gradients
        maps["integrated_grads"] = integrated_gradients(model, x, tgt)[0].cpu()

    cls = int(tgt[0])
    for name, m in maps.items():
        r = deletion_insertion(model, x, m, cls)
        scores[name] = (r["deletion_auc"], r["insertion_auc"])
        print(f"{name:18s} deletion AUC={r['deletion_auc']:.3f} (lower=better)  insertion AUC={r['insertion_auc']:.3f} (higher=better)")
    title = f"{class_names[cls]}  p={float(probs[0, cls]):.2f}"
    explanation_figure(rgb, {k: v.numpy() for k, v in maps.items()}, title, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
