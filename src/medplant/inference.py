"""Load a trained checkpoint and run single-image prediction / explanation."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .data import build_transforms, denormalize
from .models import build_model
from .utils import get_device


def load_for_inference(ckpt_path: str, device: torch.device | None = None):
    device = device or get_device()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg, class_names = ck["cfg"], ck["class_names"]
    m = cfg["model"]
    model = build_model(m["name"], len(class_names), pretrained=False, drop_path=0.0,
                        img_size=cfg["data"]["img_size"], **m.get("kwargs", {}))
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), class_names, cfg


@torch.no_grad()
def predict_pil(model, class_names, img: Image.Image, img_size: int = 224, topk: int = 5):
    device = next(model.parameters()).device
    x = build_transforms(img_size, train=False)(img.convert("RGB")).unsqueeze(0).to(device)
    probs = F.softmax(model(x), dim=1)[0].cpu()
    top = probs.topk(min(topk, len(class_names)))
    return [(class_names[i], float(p)) for p, i in zip(top.values, top.indices)]


def explain_pil(model, img: Image.Image, img_size: int = 224, method: str = "gradcam++", target: int | None = None):
    """Return (rgb uint8 image at model resolution, CAM in [0,1] at the same resolution, predicted class)."""
    from .xai.cam import compute_cam, upsample_cam

    device = next(model.parameters()).device
    x = build_transforms(img_size, train=False)(img.convert("RGB")).unsqueeze(0).to(device)
    tgt = None if target is None else torch.tensor([target], device=device)
    cam, _, t = compute_cam(model, x, tgt, method)
    cam = upsample_cam(cam, x.shape[-2:])[0].cpu().numpy()
    rgb = (denormalize(x)[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return rgb, cam, int(t[0])
