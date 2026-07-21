#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2}
PYTHON=${PYTHON:-/home/remichu/miniconda3/envs/exl_glm/bin/python}
PHYSICAL_GPU=${PHYSICAL_GPU:-0}

cd "$REPO_ROOT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$PHYSICAL_GPU
export PYTHONPATH=$REPO_ROOT

"$PYTHON" -m pytest -q tests/test_dspark.py
"$PYTHON" -u GLM/probe_dspark_reference.py \
  --device cuda:0 \
  --write-fixture
