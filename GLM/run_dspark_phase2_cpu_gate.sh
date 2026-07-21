#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2}
PYTHON=${PYTHON:-/home/remichu/miniconda3/envs/exl_glm/bin/python}

cd "$REPO_ROOT"
export PYTHONPATH=$REPO_ROOT

"$PYTHON" -m pytest -q \
  tests/test_dspark.py \
  tests/test_glm_dflash_verify.py \
  tests/test_speculative_rewind_cache.py \
  tests/test_glm_verifier_cost_down.py \
  tests/test_glm_decode_segment_graph.py

git diff --check -- \
  exllamav3/architecture/dspark.py \
  exllamav3/modules/arch_specific/dspark.py \
  exllamav3/generator/generator.py \
  tests/test_dspark.py \
  tests/test_glm_dflash_verify.py
