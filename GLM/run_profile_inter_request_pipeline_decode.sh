#!/usr/bin/env bash
# Phase-0 gate for GLM/PLAN_INTER_REQUEST_PIPELINE_DECODE_2026-07-15.md.
set -euo pipefail

readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
readonly GPU_MASK="0,6,7,2,1,3,4,5"

while IFS='=' read -r name _; do
  case "$name" in
    GLM_*|EXL3_*) unset "$name" ;;
  esac
done < <(env)

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_MASK"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$ROOT_DIR"
export PYTHONUNBUFFERED=1

export GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2
export GLM_MLA_MODE=latent
export GLM_MLA_CACHE_QUANT_BACKEND=q8
export GLM_MLA_B12X_LATENT=1
export GLM_MLA_B12X_EXTEND=1
export GLM_DSA_SPARSE=1
export GLM_MLA_ABSORBED=0
export GLM_B12X_DECODE_GRAPH=1
export GLM_IDX_DECODE_GRAPH=1
export GLM_IDX_SCORE_KERNEL=0
export GLM_IDX_SCORE_GRAPH=0
export GLM_IDX_TOPK_KERNEL=0
export GLM_IDX_TAIL_GRAPH=0
export GLM_IDX_TOPK_CAPTURE_TORCH=0
export GLM_DECODE_SEGMENT_GRAPH=0
export GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1
export GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC=1
export GLM_CONCURRENT_DECODE_SEGMENT_GRAPH=0
export GLM_CONCURRENT_BATCHED_MLA=1
export GLM_DSA_GATHER=1
export GLM_DSA_GATHER_MIN_CTX=32768
export GLM_DSA_GATHER_BOUNDS_CHECK=1
export GLM_MLA_DECODE_EINSUM_FP16=1
export GLM_MLA_DECODE_BMM=1
export GLM_DSA_PREFILL_GATHER=1
export GLM_IDX_PREFILL_QUERY_TILE=512
export GLM_IDX_PREFILL_KEY_TILE=8192
export GLM_MLA_LATENT_QSUB=16
export GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=0
export GLM_DECODE_SEGMENT_STATE_COALESCED=1
export GLM_SEG_ASYNC_STAGE=1
export GLM_PREFILL_PIPELINE=1
export GLM_PREFILL_PIPELINE_GRAPH=0
export GLM_PREFILL_PIPELINE_SYNC_SEGMENT=1
export GLM_F9_NONSM120_TF32=1
export GLM_IDX_RECONSTRUCT=
export EXL3_GEMV_BSZ1=1
export EXL3_INT8_GEMV=1

cd "$ROOT_DIR"

args=("$@")
json_out=""
for ((index = 0; index < ${#args[@]}; index++)); do
  case "${args[$index]}" in
    --json-out)
      if ((index + 1 < ${#args[@]})); then
        json_out="${args[$((index + 1))]}"
      fi
      ;;
    --json-out=*)
      json_out="${args[$index]#--json-out=}"
      ;;
  esac
done
if [[ -z "$json_out" ]]; then
  mkdir -p /home/remichu/logs
  json_out="/home/remichu/logs/glm-irpipe-phase0-$(date +%Y%m%d-%H%M%S).json"
  args+=(--json-out "$json_out")
fi
if [[ "$json_out" == *.json ]]; then
  pyspy_raw="${json_out%.json}.pyspy.raw"
else
  pyspy_raw="${json_out}.pyspy.raw"
fi
pyspy_log="${pyspy_raw}.log"

sampler_start=$SECONDS
uvx --from py-spy==0.4.2 py-spy record \
  --gil --nonblocking --rate 200 --format raw --output "$pyspy_raw" -- \
  /home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/profile_inter_request_pipeline_decode.py "${args[@]}" 2>&1 | \
  tee "$pyspy_log"
sampler_wall_seconds=$((SECONDS - sampler_start))
if [[ ! -s "$json_out" ]]; then
  echo "Phase-0 child exited before writing $json_out" >&2
  exit 1
fi

/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/profile_inter_request_pipeline_decode.py \
  --finalize-py-spy "$pyspy_raw" \
  --py-spy-rate 200 \
  --py-spy-log "$pyspy_log" \
  --py-spy-wall-seconds "$sampler_wall_seconds" \
  --json-out "$json_out"
