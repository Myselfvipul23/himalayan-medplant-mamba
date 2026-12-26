# Experiment plan

| # | Question | Setup | Report |
|---|---|---|---|
| E1 | Do Mamba backbones beat standard ones on this data? | resnet50, convnext_tiny, swin_tiny, deit_small, mambavision_t (+ vim_lite_tiny from scratch); same splits, 3 seeds | top-1, macro-F1, per-class F1, mean +/- std |
| E2 | Is it worth the cost? | `medplant.benchmark` | params, GFLOPs (note: Mamba kernels under-counted), latency, peak memory |
| E3 | How does altitude hurt? | `evaluate --robustness` (scales 1, 0.5, 0.25, 0.125) | accuracy vs scale per model |
| E4 | Is evaluation honest? | split by `obs_id` vs split by `cell` | gap between the two |
| E5 | Does pretraining matter? | mambavision_t pretrained vs vim_lite scratch; convnext with/without `drone_sim_p` | ablation table |
| E6 | Are explanations faithful? | Grad-CAM, Grad-CAM++, LayerCAM, Integrated Gradients | deletion/insertion AUC averaged over the test set |
| E7 | Shortcut learning? | `mask_energy` on a hand-masked subset (~100 images), plus background-swap test | share of saliency on the plant |
| E8 | Real drone frames | tile classifier vs YOLO + classifier | per-flight, per-altitude precision/recall |

Reporting checklist: fixed seeds, same augmentations, same epochs/patience, confidence intervals, the
confusion matrix (look-alike species), failure examples with their heatmaps, and a note on data licences.
