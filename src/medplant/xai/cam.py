"""Class-activation maps that work for any `FeatureModel` (CNN, ViT, Swin, MambaVision, Vim-style).

Mamba layers have no attention matrix, so we explain the last spatial feature map with gradient-weighted
methods instead: Grad-CAM, Grad-CAM++ and LayerCAM. For a Mamba-specific view of token-to-token
influence see the "implicit attention" literature; the model-agnostic methods in attribution.py
(Integrated Gradients, Occlusion) are good cross-checks.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

CAM_METHODS = ("gradcam", "gradcam++", "layercam")


def compute_cam(model, x: torch.Tensor, target: torch.Tensor | None = None, method: str = "gradcam++"):
    """Return (cam (B,h,w) scaled to [0,1], probs (B,C), target class (B,))."""
    if method not in CAM_METHODS:
        raise ValueError(f"method must be one of {CAM_METHODS}")
    model.eval()
    with torch.enable_grad():
        x = x.detach().clone().requires_grad_(True)  # guarantees a graph even if params are frozen
        logits, fmap = model.forward_fmap(x)
        if target is None:
            target = logits.argmax(1)
        score = logits.gather(1, target[:, None]).sum()
        grads = torch.autograd.grad(score, fmap)[0]
    A = model.fmap_to_bchw(fmap.detach()).float()
    G = model.fmap_to_bchw(grads).float()

    if method == "gradcam":
        w = G.mean((2, 3), keepdim=True)
        cam = (w * A).sum(1)
    elif method == "gradcam++":
        g2, g3 = G ** 2, G ** 3
        denom = 2 * g2 + (A * g3).sum((2, 3), keepdim=True)
        denom = torch.where(denom != 0, denom, torch.ones_like(denom))
        w = ((g2 / denom) * F.relu(G)).sum((2, 3), keepdim=True)
        cam = (w * A).sum(1)
    else:  # layercam
        cam = (F.relu(G) * A).sum(1)

    cam = F.relu(cam)
    cam = cam - cam.amin((1, 2), keepdim=True)
    cam = cam / (cam.amax((1, 2), keepdim=True) + 1e-8)
    return cam.detach(), F.softmax(logits.detach().float(), 1), target.detach()


def upsample_cam(cam: torch.Tensor, size) -> torch.Tensor:
    out = F.interpolate(cam[:, None], size=tuple(size), mode="bilinear", align_corners=False)[:, 0]
    out = out - out.amin((1, 2), keepdim=True)
    return out / (out.amax((1, 2), keepdim=True) + 1e-8)
