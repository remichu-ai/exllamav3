#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
PYTHON=/home/remichu/miniconda3/envs/exl_glm/bin/python
BASE=/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1
REFERENCE=/home/remichu/gallama/models/GLM-5.2-Full
OVERRIDE="$ROOT/GLM/glm5_2_hybrid_3p0_hq8_attn_shared_dense.yaml"
LOG_DIR=/home/remichu/logs/glm-3p0-hq8-quality-20260714
GPU_UUID=GPU-afdb5899-f06d-d000-def4-df682d08a893

mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/controller.log") 2>&1

echo "[$(date --iso-8601=seconds)] Starting 3.0bpw + HQ8 overlay quality evaluation"
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES="$GPU_UUID" \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH="$ROOT" \
GLM_MLA_MODE=latent \
GLM_MLA_ABSORBED=0 \
EXL3_INT8_GEMV=0 \
"$PYTHON" -u "$ROOT/eval/model_diff.py" \
  -ma "$BASE" \
  -mb "$REFERENCE" \
  -or "$OVERRIDE" \
  -r 100 \
  -bsz 1 \
  -d 0 2>&1 | tee "$LOG_DIR/modeldiff-3p0-hq8-overlay.log"
echo "[$(date --iso-8601=seconds)] Completed 3.0bpw + HQ8 overlay"
