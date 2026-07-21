#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
PYTHON=/home/remichu/miniconda3/envs/exl_glm/bin/python
REFERENCE=/home/remichu/gallama/models/GLM-5.2-Full
LOG_DIR=/home/remichu/logs/glm-mul1-quant-quality-20260714
GPU_UUID=GPU-afdb5899-f06d-d000-def4-df682d08a893

mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/controller.log") 2>&1

models=(
  "2.0:/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-2.0bpw-idx6.0-mul1"
  "3.0:/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1"
  "4.0:/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-4.0bpw-idx6.0-mul1-hq8"
)

for spec in "${models[@]}"; do
  label=${spec%%:*}
  model=${spec#*:}
  log="$LOG_DIR/modeldiff-${label}bpw.log"

  echo "[$(date --iso-8601=seconds)] Starting ${label}bpw: $model"
  CUDA_DEVICE_ORDER=PCI_BUS_ID \
  CUDA_VISIBLE_DEVICES="$GPU_UUID" \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH="$ROOT" \
  GLM_MLA_MODE=latent \
  GLM_MLA_ABSORBED=0 \
  EXL3_INT8_GEMV=0 \
  "$PYTHON" -u "$ROOT/eval/model_diff.py" \
    -ma "$model" \
    -mb "$REFERENCE" \
    -r 100 \
    -bsz 1 \
    -d 0 2>&1 | tee "$log"
  echo "[$(date --iso-8601=seconds)] Completed ${label}bpw"
done

echo "[$(date --iso-8601=seconds)] All MUL1 quality evaluations completed"
