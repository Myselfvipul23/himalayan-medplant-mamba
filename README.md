# Himalayan Medicinal Plant Identification: Drone Imagery, Vision Mamba and Explainable AI

Identify 12 Himalayan medicinal plant species from images, with a path from ground-level photos to drone
frames, comparing **Mamba-based backbones** against CNN/Transformer baselines and **explaining** every
prediction (Grad-CAM, Grad-CAM++, LayerCAM, Integrated Gradients, deletion/insertion scores).

> **Status: working research scaffold, no trained results yet.** The code is tested on CPU with synthetic
> data (see "What has and has not been verified"). Accuracy numbers will come from *your* runs on real data.

## Species (12, see `configs/species.yaml`)

| id | Species | Common name | Habit |
|---|---|---|---|
| 0 | *Taxus wallichiana* | Himalayan yew | tree |
| 1 | *Rhododendron arboreum* | Tree rhododendron | tree |
| 2 | *Hippophae rhamnoides* | Sea buckthorn | shrub |
| 3 | *Berberis aristata* | Indian barberry | shrub |
| 4 | *Ephedra gerardiana* | Himalayan ephedra | shrub |
| 5 | *Rheum australe* | Himalayan rhubarb | herb |
| 6 | *Aconitum heterophyllum* | Atis | herb |
| 7 | *Nardostachys jatamansi* | Spikenard | herb |
| 8 | *Picrorhiza kurroa* | Kutki | herb |
| 9 | *Swertia chirayita* | Chirata | herb |
| 10 | *Bergenia ciliata* | Pashanbhed | herb |
| 11 | *Saussurea obvallata* | Brahma Kamal | herb |

Trees and shrubs are the most realistic drone targets; small herbs are much harder from the air (see
`docs/DRONE_DATA_GUIDE.md`). Add species by appending to `species.yaml`. Have a botanist confirm the list.

## Pipeline

```
iNaturalist photos --> train/val/test (no leakage) --> classifier (Mamba vs baselines)
                                                           |
drone frame --> tiles (or YOLO patch detector) --> crops --+--> species + confidence + Grad-CAM
```

## Quick start

```bash
pip install -r requirements.txt && pip install -e .
pytest -q                                    # 14 CPU smoke tests, ~10 s

python scripts/download_inat.py --max-per-species 400   # ~1 request/s, resumable, keeps licences
python scripts/make_splits.py --group-by obs_id         # or --group-by cell for a spatial hold-out

python -m medplant.train --config configs/convnext_tiny.yaml        # baseline
python -m medplant.train --config configs/mambavision_t.yaml        # pretrained Mamba (GPU, see below)
python -m medplant.train --config configs/vim_lite_tiny.yaml        # pure-PyTorch Vim-style, from scratch

python -m medplant.evaluate --ckpt runs/convnext_tiny/best.pt --split test --robustness
python -m medplant.xai.explain --ckpt runs/convnext_tiny/best.pt --image some_plant.jpg --ig
python -m medplant.pipeline.two_stage --ckpt runs/convnext_tiny/best.pt --image drone_frame.jpg
python -m medplant.benchmark --models resnet50 convnext_tiny swin_tiny deit_small vim_lite_tiny mambavision_t
MEDPLANT_CKPT=runs/convnext_tiny/best.pt python app/demo.py
```

Override config values on the command line: `--set train.epochs=10 data.num_workers=2`.
Run everything for the comparison table: `bash scripts/run_benchmark_suite.sh`.

## Which "Vision Mamba"?

| Option | What it is | Pretrained | Needs |
|---|---|---|---|
| `mambavision_t/t2/s/b` | NVIDIA MambaVision (hybrid Mamba + attention), loaded from Hugging Face | yes (ImageNet-1K) | NVIDIA GPU, `requirements-mamba.txt` |
| `vim_lite_*` | Pure-PyTorch bidirectional Mamba, Vim-style (class token in the middle) | no | nothing (CPU ok), slow |
| `external:module:callable` | Plug in **official Vim / VMamba**: clone their repo, build their kernels, expose a callable returning an `nn.Module` | their checkpoints | their setup |
| `mambaout_tiny` | MambaOut (gated CNN, *not* an SSM), via timm | yes | a recent timm. Useful ablation: does the SSM matter? |

`MambaVision` is hybrid, so describe it in your write-up as a "Mamba-based vision backbone", not strictly Vim.
For a pure Vim/VMamba comparison use `external:`; to enable CAMs for it, define `forward_fmap` and
`fmap_to_bchw` on your module (see `models/factory.py`, `ExternalModel`).

## Explainability notes

* Mamba blocks have no attention matrix, so CAMs use gradients on the last spatial feature map. For
  class-token models (ViT/DeiT, Vim-style) the final patch tokens get zero gradient, so the map is taken from
  the tokens entering the last block. A regression test guards against blank maps.
* **Do not just eyeball heatmaps.** `xai/metrics.py` gives deletion/insertion AUC and `mask_energy`
  (share of saliency inside an annotated plant mask). Use these to test for shortcut learning on
  backgrounds (snow, scree, soil, altitude cues), which is a likely failure mode in Himalayan data.

## Experiments to run (details in `docs/EXPERIMENT_PLAN.md`)

1. Baselines vs Mamba: accuracy, macro-F1, params, latency, memory.
2. Robustness: `--robustness` re-evaluates at simulated altitudes (down-sampling 1, 0.5, 0.25, 0.125).
3. Leakage-safe evaluation: observation split vs spatial (`cell`) split; report both.
4. XAI: method comparison + background-reliance test.
5. Real drone frames (the actual goal): collect, annotate, evaluate by flight/site, not random tiles.

## What has and has not been verified

Verified in a CPU-only sandbox: 14 pytest tests (config, species list, transforms, group-split leakage,
tiling coverage, forward pass + all three CAMs on Vim-lite / ResNet / ViT / DeiT / Swin / ConvNeXt, gradient
flow, deletion/insertion, and a full train -> save -> reload -> predict loop); the CLIs for splits, train,
evaluate (+robustness), explain, two-stage tiling and benchmark on synthetic data; the downloader against a
*mocked* iNaturalist API.

**Not verified here** (no GPU or those network hosts in the sandbox): live iNaturalist download; the
`mambavision_*` path (the wrapper follows NVIDIA's published model card: `AutoModel(..., trust_remote_code=True)`
returning `(pooled, stage_features)`, and a wrong assumption fails with a clear error at the first forward pass);
the ultralytics detector path; the Gradio app; GPU mixed-precision training. Expect to fix small things on
first contact with these. Species names are resolved on iNaturalist at download time. Check the log for any
`[WARN] could not resolve` and add synonyms in `species.yaml`.

## Layout

```
configs/    base + per-model YAML, species.yaml (12 species)
scripts/    download_inat.py, make_splits.py, run_benchmark_suite.sh, colab_setup.sh
src/medplant/
  data/       dataset, leakage-aware splits, drone-condition augmentations
  models/     factory (timm / MambaVision / Vim-lite / external), vim_lite.py
  xai/        cam.py, attribution.py (Captum), metrics.py, visualize.py, explain.py
  pipeline/   tiling.py, two_stage.py (tile classifier or YOLO detector + classifier)
  train.py  evaluate.py  benchmark.py  inference.py
app/demo.py   Gradio UI
docs/         ETHICS_AND_PERMISSIONS.md, DRONE_DATA_GUIDE.md, EXPERIMENT_PLAN.md
tests/        CPU smoke tests
```

## Responsible use

Identification aid only, not medical advice. Many of these species are threatened and over-collected: do not
harvest, and do not publish precise coordinates. Read `docs/ETHICS_AND_PERMISSIONS.md` before any flight.
iNaturalist images keep their original licences (stored in the manifest); credit observers if you publish.
