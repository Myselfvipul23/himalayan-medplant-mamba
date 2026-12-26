"""Quantitative checks for explanations (don't just eyeball heatmaps!).

* deletion  AUC (lower is better): remove the most salient pixels first; confidence should drop fast.
* insertion AUC (higher is better): add the most salient pixels first onto a blurred image.
* mask_energy: share of saliency that falls inside a ground-truth plant mask (needs annotated masks) -
  a direct test for background shortcut learning (snow, rock, soil, altitude cues).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur


@torch.no_grad()
def deletion_insertion(model, x: torch.Tensor, saliency: torch.Tensor, target: int,
                       steps: int = 20, chunk: int = 8) -> dict:
    """x: (1,3,H,W) normalised; saliency: (H,W) at image resolution."""
    model.eval()
    _, _, H, W = x.shape
    order = torch.argsort(saliency.flatten().to(x.device), descending=True)
    n = order.numel()
    blurred = gaussian_blur(x, kernel_size=[51, 51], sigma=[10.0, 10.0])
    out = {}
    for mode in ("deletion", "insertion"):
        base = torch.zeros_like(x) if mode == "deletion" else blurred
        src = x
        inputs = []
        for i in range(steps + 1):
            k = int(n * i / steps)
            mask = torch.zeros(n, device=x.device)
            mask[order[:k]] = 1.0
            mask = mask.view(1, 1, H, W)
            inputs.append(base * mask + src * (1 - mask) if mode == "deletion" else src * mask + base * (1 - mask))
        probs = []
        for j in range(0, len(inputs), chunk):
            p = F.softmax(model(torch.cat(inputs[j : j + chunk])), 1)[:, target]
            probs.extend(p.float().cpu().tolist())
        probs = np.asarray(probs)
        out[f"{mode}_auc"] = float(np.sum((probs[1:] + probs[:-1]) / 2) / steps)
        out[f"{mode}_curve"] = probs.tolist()
    return out


def mask_energy(saliency: torch.Tensor, mask: torch.Tensor) -> float:
    s = saliency.float()
    return float((s * mask.float()).sum() / (s.sum() + 1e-8))
