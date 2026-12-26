#!/usr/bin/env bash
# Google Colab / Kaggle (GPU runtime). Installs the project and, optionally, the Mamba kernels.
set -e
pip install -q -r requirements.txt
pip install -q -e .
if [ "$1" == "--mamba" ]; then
  # Needs a CUDA toolkit matching your torch build; compilation can take 10-30 minutes.
  pip install -q -r requirements-mamba.txt
fi
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
