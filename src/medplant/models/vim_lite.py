"""A compact, pure-PyTorch Vision Mamba (Vim-style) for learning, ablations and CPU smoke tests.

* Bidirectional selective state-space (S6) mixer per block, class token in the middle of the sequence
  (as in Vim). The selective scan is a plain Python loop over tokens, so it needs no CUDA kernels but is
  MUCH slower than the official fused kernels, and there are no pretrained weights.
* For serious experiments use pretrained MambaVision (`mambavision_t`) or the official Vim / VMamba repos
  via `external:module:callable` (see README).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class SelectiveScan(nn.Module):
    """Mamba S6: input-dependent (dt, B, C) with ZOH discretisation of A, run as a sequential scan."""

    def __init__(self, d_inner: int, d_state: int = 16, dt_min: float = 1e-3, dt_max: float = 0.1):
        super().__init__()
        self.d_inner, self.d_state = d_inner, d_state
        self.dt_rank = math.ceil(d_inner / 16)
        self.x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)
        dt = torch.exp(torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)).clamp(min=1e-4)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_inner))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, L, D)
        in_dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            B, L, D = x.shape
            A = -torch.exp(self.A_log.float())                                   # (D, N)
            dt, Bm, Cm = self.x_proj(x).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
            dt = F.softplus(self.dt_proj(dt))                                    # (B, L, D)
            h = x.new_zeros(B, D, self.d_state)
            ys = []
            for t in range(L):
                dt_t = dt[:, t].unsqueeze(-1)                                    # (B, D, 1)
                h = torch.exp(dt_t * A) * h + dt_t * Bm[:, t].unsqueeze(1) * x[:, t].unsqueeze(-1)
                ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1))                   # (B, D)
            y = torch.stack(ys, dim=1) + x * self.D
        return y.to(in_dtype)


class BiMambaMixer(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2, d_conv: int = 4):
        super().__init__()
        d_inner = expand * d_model
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv_f = nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner, padding=d_conv - 1)
        self.conv_b = nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner, padding=d_conv - 1)
        self.ssm_f = SelectiveScan(d_inner, d_state)
        self.ssm_b = SelectiveScan(d_inner, d_state)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

    @staticmethod
    def _branch(x, conv, ssm):
        L = x.shape[1]
        x = conv(x.transpose(1, 2))[..., :L].transpose(1, 2)
        return ssm(F.silu(x))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        x, z = self.in_proj(u).chunk(2, dim=-1)
        y_f = self._branch(x, self.conv_f, self.ssm_f)
        y_b = self._branch(x.flip(1), self.conv_b, self.ssm_b).flip(1)
        return self.out_proj((y_f + y_b) * 0.5 * F.silu(z))


class DropPath(nn.Module):
    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty(x.shape[0], *([1] * (x.ndim - 1))).bernoulli_(keep)
        return x * mask / keep


class VimBlock(nn.Module):
    def __init__(self, dim, d_state, drop_path):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mixer = BiMambaMixer(dim, d_state)
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        return x + self.drop_path(self.mixer(self.norm(x)))


class VimLite(nn.Module):
    def __init__(self, img_size=224, patch_size=16, dim=192, depth=12, d_state=16, num_classes=1000,
                 drop_path=0.0, use_checkpoint=False):
        super().__init__()
        self.grid = img_size // patch_size
        self.n_patches = self.grid ** 2
        self.mid = self.n_patches // 2
        self.dim = dim
        self.use_checkpoint = use_checkpoint
        self.patch_embed = nn.Conv2d(3, dim, patch_size, patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches + 1, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        dpr = [x.item() for x in torch.linspace(0, drop_path, depth)]
        self.blocks = nn.ModuleList([VimBlock(dim, d_state, dpr[i]) for i in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward_tokens(self, x: torch.Tensor, return_prelast: bool = False):
        """Final normalised tokens. With return_prelast=True also return the tokens entering the last block.

        The classifier reads only the class token, so the *final* patch tokens get zero gradient. CAMs
        therefore use the tokens entering the last block (they still influence the class token through
        that block's scan), which is the usual trick for class-token models.
        """
        p = self.patch_embed(x).flatten(2).transpose(1, 2)                       # (B, N, D)
        cls = self.cls_token.expand(p.shape[0], -1, -1)
        t = torch.cat([p[:, : self.mid], cls, p[:, self.mid :]], dim=1) + self.pos_embed
        prelast = t
        for i, blk in enumerate(self.blocks):
            if i == len(self.blocks) - 1:
                prelast = t
            t = checkpoint(blk, t, use_reentrant=False) if (self.use_checkpoint and self.training) else blk(t)
        t = self.norm(t)
        return (t, prelast) if return_prelast else t

    def tokens_to_map(self, t: torch.Tensor) -> torch.Tensor:
        patches = torch.cat([t[:, : self.mid], t[:, self.mid + 1 :]], dim=1)     # drop cls token
        return patches.transpose(1, 2).reshape(t.shape[0], self.dim, self.grid, self.grid)

    def forward(self, x):
        return self.head(self.forward_tokens(x)[:, self.mid])
