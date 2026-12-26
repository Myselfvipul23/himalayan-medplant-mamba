PY ?= python

install:
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .

data:
	$(PY) scripts/download_inat.py --species configs/species.yaml --out data --max-per-species 400

splits:
	$(PY) scripts/make_splits.py --manifest data/manifest.csv --group-by obs_id

train-convnext:
	$(PY) -m medplant.train --config configs/convnext_tiny.yaml

train-mambavision:
	$(PY) -m medplant.train --config configs/mambavision_t.yaml

train-vim-lite:
	$(PY) -m medplant.train --config configs/vim_lite_tiny.yaml

eval:
	$(PY) -m medplant.evaluate --ckpt runs/mambavision_t/best.pt --split test --robustness

bench:
	$(PY) -m medplant.benchmark --models resnet50 convnext_tiny swin_tiny deit_small vim_lite_tiny mambavision_t

demo:
	MEDPLANT_CKPT=runs/mambavision_t/best.pt $(PY) app/demo.py

test:
	$(PY) -m pytest -q
