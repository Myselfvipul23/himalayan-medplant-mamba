"""CPU smoke tests: no network, no GPU, no pretrained weights needed."""
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from medplant.config import load_config
from medplant.data import DroneSim, FixedDegrade, assign_splits, build_transforms, leakage_report
from medplant.models import build_model
from medplant.pipeline import tile_coords
from medplant.xai import CAM_METHODS, compute_cam, deletion_insertion, upsample_cam


def test_species_file_has_at_least_10():
    sp = yaml.safe_load(open("configs/species.yaml"))["species"]
    assert len(sp) >= 10
    assert [s["id"] for s in sp] == list(range(len(sp)))
    assert len({s["name"] for s in sp}) == len(sp)


def test_config_inheritance_and_override():
    cfg = load_config("configs/mambavision_t.yaml", ["train.epochs=3", "data.num_workers=0"])
    assert cfg["model"]["name"] == "mambavision_t"
    assert cfg["train"]["epochs"] == 3 and cfg["data"]["img_size"] == 224


def test_drone_sim_and_degrade_keep_size():
    img = Image.fromarray((np.random.rand(120, 160, 3) * 255).astype("uint8"))
    assert DroneSim(p=1.0)(img).size == img.size
    assert FixedDegrade(0.25)(img).size == img.size
    x = build_transforms(64, train=True, drone_sim_p=1.0)(img)
    assert x.shape == (3, 64, 64)


def test_splits_have_no_group_leakage():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"path": [f"p{i}" for i in range(600)], "label": rng.integers(0, 5, 600)})
    df["obs_id"] = [f"{l}_{rng.integers(0, 40)}" for l in df["label"]]
    df["cell"] = rng.integers(0, 30, 600).astype(str)
    for mode in ("obs_id", "cell"):
        df["split"] = assign_splits(df, group_by=mode)
        rep = leakage_report(df, "split", "obs_id" if mode == "obs_id" else "cell")
        assert rep["leaking_groups"] == 0
        assert set(df["split"]) == {"train", "val", "test"}


def test_tiles_cover_frame():
    W, H, tile = 1900, 1100, 640
    cover = np.zeros((H, W), bool)
    for x, y in tile_coords(W, H, tile, 0.25):
        cover[y : y + tile, x : x + tile] = True
    assert cover.all()


@pytest.mark.parametrize("name", ["vim_lite_nano", "timm:resnet18", "timm:vit_tiny_patch16_224", "timm:deit_small_patch16_224", "timm:swin_tiny_patch4_window7_224", "timm:convnext_atto"])
def test_models_and_all_cams(name):
    size = 64 if name == "vim_lite_nano" else 224
    kw = {"img_size": size}
    torch.manual_seed(0)
    model = build_model(name, 5, pretrained=False, **kw).eval()
    x = torch.randn(2, 3, size, size)
    assert model(x).shape == (2, 5)
    for method in CAM_METHODS:
        cam, probs, t = compute_cam(model, x, None, method)
        assert cam.ndim == 3 and cam.shape[0] == 2
        assert 0.0 <= float(cam.min()) and float(cam.max()) <= 1.0 + 1e-5
        # regression test: class-token models used to give all-zero (blank) maps
        assert float(cam.flatten(1).std(1).min()) > 1e-4, f"{name}/{method}: degenerate CAM"
        assert upsample_cam(cam, (size, size)).shape == (2, size, size)
        assert torch.allclose(probs.sum(1), torch.ones(2), atol=1e-4)


def test_deletion_insertion_bounds():
    model = build_model("vim_lite_nano", 4, pretrained=False, img_size=64).eval()
    x = torch.randn(1, 3, 64, 64)
    cam, _, t = compute_cam(model, x, None, "gradcam")
    r = deletion_insertion(model, x, upsample_cam(cam, (64, 64))[0], int(t[0]), steps=5)
    assert 0 <= r["deletion_auc"] <= 1 and 0 <= r["insertion_auc"] <= 1


def test_vim_lite_gradients_flow():
    model = build_model("vim_lite_nano", 3, pretrained=False, img_size=64, use_checkpoint=True).train()
    loss = model(torch.randn(2, 3, 64, 64)).sum()
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_end_to_end_training_smoke(tmp_path):
    from medplant.train import run_training
    from medplant.inference import load_for_inference, predict_pil

    rng = np.random.default_rng(0)
    species = {"species": [{"id": i, "name": f"Plantus sp{i}", "common": f"c{i}"} for i in range(3)]}
    (tmp_path / "species.yaml").write_text(yaml.safe_dump(species))
    rows = []
    for label in range(3):
        for k in range(12):
            base = np.zeros((80, 80, 3), np.uint8)
            base[..., label] = 180  # class-dependent colour so the task is learnable
            arr = np.clip(base + rng.integers(0, 60, base.shape), 0, 255).astype(np.uint8)
            rel = f"img/{label}_{k}.jpg"
            (tmp_path / "img").mkdir(exist_ok=True)
            Image.fromarray(arr).save(tmp_path / rel)
            rows.append({"path": rel, "label": label, "obs_id": f"{label}_{k}",
                         "split": "train" if k < 8 else ("val" if k < 10 else "test")})
    pd.DataFrame(rows).to_csv(tmp_path / "manifest.csv", index=False)
    cfg = load_config("configs/vim_lite_tiny.yaml", [
        f"data.species_file='{tmp_path / 'species.yaml'}'", f"data.manifest='{tmp_path / 'manifest.csv'}'",
        f"data.root='{tmp_path}'", "data.img_size=64", "data.num_workers=0", "data.drone_sim_p=0.3",
        "model.name='vim_lite_nano'", "model.kwargs={}", "train.epochs=2", "train.batch_size=8",
        "train.warmup_epochs=0", "train.amp='none'", f"train.output_dir='{tmp_path / 'run'}'"])
    res = run_training(cfg)
    assert (tmp_path / "run" / "best.pt").exists()
    model, names, _ = load_for_inference(str(tmp_path / "run" / "best.pt"))
    top = predict_pil(model, names, Image.open(tmp_path / "img/0_0.jpg"), 64)
    assert len(top) == 3 and abs(sum(p for _, p in top) - 1) < 1e-3
