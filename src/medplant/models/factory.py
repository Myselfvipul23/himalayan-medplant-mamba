"""Model registry. Every model is wrapped as a `FeatureModel`, which exposes the last spatial feature map
so the same Grad-CAM code works for CNNs, ViTs, Swin and Mamba backbones.

Names:
  resnet50 | convnext_tiny | swin_tiny | deit_small | mambaout_tiny   (timm; MambaOut is a gated CNN, not an SSM)
  timm:<any_timm_model_name>
  mambavision_t | mambavision_t2 | mambavision_s | mambavision_b      (pretrained hybrid Mamba; GPU + mamba-ssm)
  vim_lite_nano | vim_lite_tiny | vim_lite_small                     (pure-PyTorch Vim-style, from scratch)
  external:<module>:<callable>   e.g. a Vim / VMamba constructor you installed; called as callable(num_classes=N)
"""
from __future__ import annotations

import importlib
from typing import Iterable

import torch
import torch.nn as nn

from .vim_lite import VimLite

TIMM_SHORTCUTS = {
    "resnet50": "resnet50",
    "convnext_tiny": "convnext_tiny",
    "swin_tiny": "swin_tiny_patch4_window7_224",
    "deit_small": "deit_small_patch16_224",
    "efficientnet_b0": "efficientnet_b0",
    "mambaout_tiny": "mambaout_tiny",
}
# name -> (HuggingFace repo, pooled feature dim)
MAMBAVISION = {
    "mambavision_t": ("nvidia/MambaVision-T-1K", 640),
    "mambavision_t2": ("nvidia/MambaVision-T2-1K", 640),
    "mambavision_s": ("nvidia/MambaVision-S-1K", 768),
    "mambavision_b": ("nvidia/MambaVision-B-1K", 1024),
}
VIM_LITE = {
    "vim_lite_nano": dict(dim=48, depth=2, d_state=8),
    "vim_lite_tiny": dict(dim=192, depth=12, d_state=16),
    "vim_lite_small": dict(dim=384, depth=12, d_state=16),
}


def available_models() -> list[str]:
    return sorted([*TIMM_SHORTCUTS, *MAMBAVISION, *VIM_LITE])


class FeatureModel(nn.Module):
    """forward(x) -> logits;  forward_fmap(x) -> (logits, fmap);  fmap_to_bchw(t) -> (B,C,H,W).

    `fmap` is the tensor that lies on the autograd path to the logits (any layout); apply
    `fmap_to_bchw` to both the activations and their gradients before computing a CAM.
    """

    def forward_fmap(self, x):
        raise NotImplementedError

    def fmap_to_bchw(self, t: torch.Tensor) -> torch.Tensor:
        return t

    def head_parameters(self) -> Iterable[nn.Parameter]:
        raise NotImplementedError


class TimmModel(FeatureModel):
    def __init__(self, name, num_classes, pretrained, drop_path=0.0):
        super().__init__()
        import timm

        kw = {"drop_path_rate": drop_path} if drop_path > 0 else {}
        self.net = timm.create_model(name, pretrained=pretrained, num_classes=num_classes, **kw)

    def forward(self, x):
        return self.net(x)

    def _cls_token_vit(self) -> bool:
        return (hasattr(self.net, "blocks") and getattr(self.net, "num_prefix_tokens", 0) > 0
                and getattr(self.net, "global_pool", None) == "token")

    def forward_fmap(self, x):
        if self._cls_token_vit():
            # Class-token readout => final patch tokens have zero gradient. Use the input of the last block.
            store = {}
            h = self.net.blocks[-1].register_forward_pre_hook(lambda m, args: store.__setitem__("x", args[0]))
            try:
                logits = self.net(x)
            finally:
                h.remove()
            return logits, store["x"]
        raw = self.net.forward_features(x)
        return self.net.forward_head(raw), raw

    def fmap_to_bchw(self, t):
        if t.ndim == 3:  # ViT tokens (B, prefix+N, C)
            t = t[:, getattr(self.net, "num_prefix_tokens", 0):]
            g = int(round(t.shape[1] ** 0.5))
            return t.transpose(1, 2).reshape(t.shape[0], t.shape[2], g, g)
        c = self.net.num_features
        if t.shape[1] == c:
            return t
        if t.shape[-1] == c:  # NHWC (Swin)
            return t.permute(0, 3, 1, 2)
        raise ValueError(f"Cannot infer layout of feature map {tuple(t.shape)}")

    def head_parameters(self):
        return self.net.get_classifier().parameters()


class MambaVisionModel(FeatureModel):
    """Pretrained NVIDIA MambaVision backbone (HuggingFace, trust_remote_code) + new linear head."""

    def __init__(self, hf_id, feat_dim, num_classes, pretrained=True, drop=0.0):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        if pretrained:
            self.backbone = AutoModel.from_pretrained(hf_id, trust_remote_code=True)
        else:
            try:
                cfg = AutoConfig.from_pretrained(hf_id, trust_remote_code=True)
                self.backbone = AutoModel.from_config(cfg, trust_remote_code=True)
            except Exception:  # fall back to downloading weights; they are overwritten by load_state_dict
                self.backbone = AutoModel.from_pretrained(hf_id, trust_remote_code=True)
        self.feat_dim = feat_dim
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(feat_dim, num_classes))

    def _run(self, x):
        pooled, feats = self.backbone(x)  # (B, C), list of per-stage maps
        if pooled.shape[-1] != self.feat_dim:
            raise RuntimeError(f"Expected pooled dim {self.feat_dim}, got {pooled.shape[-1]}; update MAMBAVISION table")
        return pooled, feats

    def forward(self, x):
        return self.head(self._run(x)[0])

    def forward_fmap(self, x):
        pooled, feats = self._run(x)
        return self.head(pooled), feats[-1]

    def head_parameters(self):
        return self.head.parameters()


class VimLiteModel(FeatureModel):
    def __init__(self, cfg, num_classes, img_size, drop_path, use_checkpoint):
        super().__init__()
        self.net = VimLite(img_size=img_size, num_classes=num_classes, drop_path=drop_path,
                           use_checkpoint=use_checkpoint, **cfg)

    def forward(self, x):
        return self.net(x)

    def forward_fmap(self, x):
        t, prelast = self.net.forward_tokens(x, return_prelast=True)
        return self.net.head(t[:, self.net.mid]), prelast

    def fmap_to_bchw(self, t):
        return self.net.tokens_to_map(t)

    def head_parameters(self):
        return self.net.head.parameters()


class ExternalModel(FeatureModel):
    """Wrap any nn.Module returning logits. Define `forward_fmap`/`fmap_to_bchw` on it to enable CAMs."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)

    def forward_fmap(self, x):
        if not hasattr(self.net, "forward_fmap"):
            raise NotImplementedError("External model must implement forward_fmap(x) -> (logits, fmap) for CAMs")
        return self.net.forward_fmap(x)

    def fmap_to_bchw(self, t):
        return self.net.fmap_to_bchw(t) if hasattr(self.net, "fmap_to_bchw") else t

    def head_parameters(self):
        if hasattr(self.net, "head"):
            return self.net.head.parameters()
        return list(self.net.parameters())[-2:]


def build_model(name: str, num_classes: int, pretrained: bool = True, drop_path: float = 0.0,
                img_size: int = 224, use_checkpoint: bool = False, **kwargs) -> FeatureModel:
    if name in TIMM_SHORTCUTS:
        return TimmModel(TIMM_SHORTCUTS[name], num_classes, pretrained, drop_path)
    if name.startswith("timm:"):
        return TimmModel(name[5:], num_classes, pretrained, drop_path)
    if name in MAMBAVISION:
        hf_id, dim = MAMBAVISION[name]
        return MambaVisionModel(hf_id, dim, num_classes, pretrained, **kwargs)
    if name in VIM_LITE:
        return VimLiteModel(VIM_LITE[name], num_classes, img_size, drop_path, use_checkpoint)
    if name.startswith("external:"):
        _, module, fn = name.split(":", 2)
        net = getattr(importlib.import_module(module), fn)(num_classes=num_classes, **kwargs)
        return ExternalModel(net)
    raise ValueError(f"Unknown model '{name}'. Available: {available_models()} (or timm:/external: prefixes)")
