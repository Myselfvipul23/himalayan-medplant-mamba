"""Image transforms, including a simulator for drone imaging conditions.

Ground-level iNaturalist photos look very different from drone imagery: plants are smaller in the
frame (higher altitude => coarser ground sampling distance), and images suffer from motion blur,
haze and compression. `DroneSim` approximates this so the classifier sees degraded views in training,
and `FixedDegrade` lets you measure robustness at controlled "altitudes" at test time.
This is a proxy, NOT a replacement for real drone data.
"""
from __future__ import annotations

import io
import random

import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _motion_blur(img: Image.Image, length: int) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    vertical = random.random() < 0.5
    if vertical:
        arr = arr.transpose(1, 0, 2)
    width = arr.shape[1]
    padded = np.pad(arr, ((0, 0), (0, length - 1), (0, 0)), mode="edge")
    acc = np.zeros_like(arr)
    for i in range(length):
        acc += padded[:, i : i + width, :]
    acc /= length
    if vertical:
        acc = acc.transpose(1, 0, 2)
    return Image.fromarray(np.clip(acc, 0, 255).astype(np.uint8))


class DroneSim:
    """Randomly degrade a PIL image to mimic drone capture at altitude."""

    def __init__(self, p=0.5, scale_range=(0.15, 0.6), blur_p=0.3, motion_p=0.3,
                 haze_p=0.2, jpeg_p=0.3):
        self.p, self.scale_range = p, scale_range
        self.blur_p, self.motion_p, self.haze_p, self.jpeg_p = blur_p, motion_p, haze_p, jpeg_p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        w, h = img.size
        s = random.uniform(*self.scale_range)  # simulated loss of resolution with altitude
        img = img.resize((max(8, int(w * s)), max(8, int(h * s))), Image.BILINEAR)
        img = img.resize((w, h), Image.BICUBIC)
        if random.random() < self.blur_p:
            img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.5, 2.0)))
        if random.random() < self.motion_p:
            img = _motion_blur(img, random.randint(3, 9))
        if random.random() < self.haze_p:
            img = Image.blend(img, Image.new("RGB", img.size, (205, 210, 220)), random.uniform(0.05, 0.25))
        if random.random() < self.jpeg_p:
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=random.randint(30, 80))
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        return img


class FixedDegrade:
    """Deterministic down-then-up sampling by `scale` (1.0 = no degradation)."""

    def __init__(self, scale: float):
        self.scale = scale

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.scale >= 1.0:
            return img
        w, h = img.size
        small = img.resize((max(8, int(w * self.scale)), max(8, int(h * self.scale))), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)


def build_transforms(img_size: int = 224, train: bool = False, drone_sim_p: float = 0.0):
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        ops = [DroneSim(p=drone_sim_p)] if drone_sim_p > 0 else []
        ops += [
            T.RandomResizedCrop(img_size, scale=(0.35, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),  # valid for top-down drone views
            T.RandomApply([T.RandomRotation(30)], p=0.3),
            T.ColorJitter(0.3, 0.3, 0.2, 0.02),
            T.ToTensor(),
            norm,
            T.RandomErasing(p=0.25, value="random"),
        ]
    else:
        ops = [T.Resize((img_size, img_size)), T.ToTensor(), norm]
    return T.Compose(ops)


def denormalize(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0, 1)
