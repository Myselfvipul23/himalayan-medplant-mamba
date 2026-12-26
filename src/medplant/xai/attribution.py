"""Model-agnostic attribution via Captum (pip install captum): Integrated Gradients and Occlusion."""
from __future__ import annotations

import torch


def _to_map(attr: torch.Tensor) -> torch.Tensor:
    m = attr.abs().sum(1)  # (B, H, W)
    m = m - m.amin((1, 2), keepdim=True)
    return m / (m.amax((1, 2), keepdim=True) + 1e-8)


def integrated_gradients(model, x, target, n_steps: int = 32, internal_batch_size: int = 4):
    from captum.attr import IntegratedGradients

    model.eval()
    ig = IntegratedGradients(model)
    attr = ig.attribute(x, baselines=torch.zeros_like(x), target=target, n_steps=n_steps,
                        internal_batch_size=internal_batch_size)
    return _to_map(attr.detach())


def occlusion(model, x, target, window: int = 32, stride: int = 16):
    from captum.attr import Occlusion

    model.eval()
    attr = Occlusion(model).attribute(x, sliding_window_shapes=(3, window, window), strides=(3, stride, stride),
                                      target=target, baselines=0.0)
    return _to_map(-attr.detach())  # drop in score when occluded => important (so negate)
