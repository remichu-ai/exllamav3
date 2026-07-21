#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 CACHE_TOKENS" >&2
  exit 2
fi

TOKENS=$1
ROOT=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
PYTHON=/home/remichu/miniconda3/envs/exl_glm/bin/python
MODEL=/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8
PLACEMENT="$ROOT/GLM/glm5_2_placement_8gpu_3bpw_768k_ep64.yaml"
LOG_DIR=${LOG_DIR:-/home/remichu/logs/glm-3p1-q8-capacity}
GPU_UUIDS=GPU-afdb5899-f06d-d000-def4-df682d08a893,GPU-24d0f2c8-1f83-0e4c-71c3-325d845891a5,GPU-d61e1fd6-37ca-e586-0c72-fc6e337d4af4,GPU-e2a470d1-34b7-0a9d-a6dd-4361e7363123,GPU-ad2e7d8f-3631-168e-87af-decdd68542b3,GPU-4dbed925-8c1c-4bab-6aee-139c3fd0103d,GPU-f0ff1060-9b90-b918-f27d-9f79888edb56,GPU-870e18e2-00be-77ae-6331-745c300ed11e

mkdir -p "$LOG_DIR"
exec > >(tee "$LOG_DIR/${TOKENS}.log") 2>&1

CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES="$GPU_UUIDS" \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH="$ROOT" \
GLM_MLA_MODE=latent \
GLM_MLA_CACHE_QUANT_BACKEND=q8 \
GLM_MLA_B12X_LATENT=0 \
GLM_MLA_B12X_EXTEND=0 \
GLM_MLA_ABSORBED=0 \
GLM_DSA_SPARSE=1 \
GLM_DSA_GATHER=1 \
GLM_DSA_GATHER_MIN_CTX=0 \
GLM_DSA_PREFILL_GATHER=1 \
GLM_IDX_PREFILL_QUERY_TILE=256 \
GLM_IDX_PREFILL_KEY_TILE=4096 \
GLM_MLA_LATENT_QSUB=8 \
GLM_DECODE_SEGMENT_GRAPH=0 \
GLM_PREFILL_PIPELINE=0 \
GLM_PREFILL_PIPELINE_GRAPH=0 \
GLM_MOE_EP_ISLAND=1 \
GLM_MOE_EP_CPU_BOUNCE=1 \
EXL3_INT8_GEMV=1 \
EXL3_GEMV_BSZ1=1 \
"$PYTHON" -u "$ROOT/GLM/probe_cache_capacity.py" \
  -m "$MODEL" \
  --placement_yaml "$PLACEMENT" \
  --cache_tokens "$TOKENS" \
  --cache_quant q8 \
  --max_chunk 1024 \
  --prompt_tokens 1024 \
  --n_warm 2 \
  --n_meas 8 \
  --reserve 0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25 \
  --result_json "$LOG_DIR/${TOKENS}.json"
