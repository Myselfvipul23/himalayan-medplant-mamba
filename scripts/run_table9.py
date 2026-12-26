"""Table 9: Explanation Faithfulness over N test images.
Outputs CSV with deletion/insertion AUC per method.
"""
import argparse
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from PIL import Image

from medplant.inference import load_for_inference
from medplant.data.transforms import build_transforms
from medplant.xai.cam import compute_cam, upsample_cam
from medplant.xai.attribution import integrated_gradients, occlusion
from medplant.xai.metrics import deletion_insertion


def _prep_saliency(sal, size):
    """Unwrap tuple/list, ensure (H,W) at image resolution."""
    if isinstance(sal, (tuple, list)):
        sal = sal[0]
    if not isinstance(sal, torch.Tensor):
        raise TypeError(f"saliency is {type(sal)}, expected Tensor")
    if sal.dim() == 4:
        sal = sal[:, 0] if sal.shape[1] == 1 else sal.mean(1)
    if sal.dim() == 2:
        sal = sal.unsqueeze(0)
    # sal: (1, h, w) -> upsample to (1, H, W)
    if sal.shape[-2:] != size:
        sal = upsample_cam(sal, size)
    elif sal.dim() == 3:
        # still renormalize
        sal = sal - sal.amin((1, 2), keepdim=True)
        sal = sal / (sal.amax((1, 2), keepdim=True) + 1e-8)
    return sal.squeeze(0)  # (H, W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/deit_small/best.pt")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--ig-steps", type=int, default=16)
    ap.add_argument("--out", default="runs/table9_faithfulness.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--methods", nargs="+",
                    default=["gradcam", "gradcam++", "layercam", "integrated_grads", "occlusion", "random"])
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, cfg = load_for_inference(args.ckpt, device)
    model.eval()

    size = int(cfg["data"].get("img_size", 224))
    tf = build_transforms(size, train=False)

    df = pd.read_csv("data/manifest.csv")
    test_df = df[df["split"] == "test"].sample(
        n=min(args.n, (df["split"] == "test").sum()), random_state=args.seed
    )

    scores = {m: [] for m in args.methods}

    for i, row in test_df.iterrows():
        img_path = Path("data") / row["path"]
        if not img_path.exists():
            continue
        img = Image.open(img_path).convert("RGB")
        x = tf(img).unsqueeze(0).to(device)
        H, W = x.shape[-2], x.shape[-1]

        target_int = int(row["label"])
        target_t = torch.tensor([target_int], device=device)

        for m in args.methods:
            try:
                if m == "random":
                    sal = torch.rand_like(x[:, :1])
                elif m == "integrated_grads":
                    sal = integrated_gradients(model, x, target_t, n_steps=args.ig_steps)
                elif m == "occlusion":
                    sal = occlusion(model, x, target_t, window=32, stride=16)
                else:
                    sal = compute_cam(model, x, target_t, method=m)

                sal = _prep_saliency(sal, (H, W)).to(device)
                r = deletion_insertion(model, x, sal, target_int)
                scores[m].append((r["deletion_auc"], r["insertion_auc"]))
            except Exception as e:
                print(f"[warn] {m} failed on {row['path']}: {e}")

        if (i + 1) % 10 == 0:
            print(f"processed {i+1}/{len(test_df)}")

    rows = []
    for m in args.methods:
        if not scores[m]:
            continue
        arr = np.array(scores[m])
        rows.append({
            "method": m,
            "deletion_auc": float(arr[:, 0].mean()),
            "insertion_auc": float(arr[:, 1].mean()),
            "n_images": len(arr),
        })

    out = pd.DataFrame(rows)
    print("\n=== Table 9: Explanation Faithfulness ===")
    print(out.to_string(index=False))
    out.to_csv(args.out, index=False)
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()