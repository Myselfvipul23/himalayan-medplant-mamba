#!/usr/bin/env bash
# Train every model in the comparison with identical settings, then evaluate (incl. drone-altitude robustness).
set -e
for cfg in resnet50 convnext_tiny swin_tiny deit_small mambavision_t vim_lite_tiny; do
  python -m medplant.train --config configs/${cfg}.yaml
  python -m medplant.evaluate --ckpt runs/${cfg}/best.pt --split test --robustness
done
python -m medplant.benchmark --models resnet50 convnext_tiny swin_tiny deit_small vim_lite_tiny mambavision_t
