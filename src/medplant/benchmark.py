"""Compare model cost: parameters, GFLOPs, latency, throughput, peak memory.

  python -m medplant.benchmark --models resnet50 convnext_tiny swin_tiny deit_small vim_lite_tiny mambavision_t

GFLOPs come from torch's FlopCounterMode, which does NOT see fused custom CUDA kernels (e.g. Mamba's
selective scan), so Mamba FLOPs are under-counted - report measured latency/memory alongside.
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
import torch

from .models import build_model
from .utils import get_device


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def bench_one(name, device, img_size=224, num_classes=12, batch=32, iters=10):
    model = build_model(name, num_classes, pretrained=False, img_size=img_size).to(device).eval()
    params = sum(p.numel() for p in model.parameters()) / 1e6
    x1 = torch.randn(1, 3, img_size, img_size, device=device)
    xb = torch.randn(batch, 3, img_size, img_size, device=device)
    gflops = float("nan")
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc:
            model(x1)
        gflops = fc.get_total_flops() / 1e9
    except Exception:
        pass
    for _ in range(2):
        model(x1)
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(iters):
        model(x1)
    _sync(device)
    lat_ms = (time.time() - t0) / iters * 1000
    t0 = time.time()
    for _ in range(max(2, iters // 3)):
        model(xb)
    _sync(device)
    thr = batch * max(2, iters // 3) / (time.time() - t0)
    mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else float("nan")
    return {"model": name, "params_M": round(params, 2), "GFLOPs": round(gflops, 2),
            "latency_ms_bs1": round(lat_ms, 1), "throughput_img_s": round(thr, 1), "peak_mem_MB": round(mem, 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--out", default="runs/benchmark.csv")
    args = ap.parse_args()
    device = get_device()
    rows = []
    for name in args.models:
        try:
            rows.append(bench_one(name, device, args.img_size))
        except Exception as e:  # e.g. Mamba kernels missing on CPU
            rows.append({"model": name, "error": str(e)[:120]})
        print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
