#!/usr/bin/env bash
set -euo pipefail

readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
readonly MODEL="/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8"
readonly PLACEMENT="$ROOT_DIR/GLM/glm5_2_placement_8gpu_3p1_q8_256k_fast.yaml"
readonly GPU_MASK="0,6,7,2,1,3,4,5"

usage() {
  printf '%s\n' \
    "Usage: bash GLM/run_host_l2_phase5_production.sh --length 32768|65536" \
    "" \
    "Runs the Phase 5 cold/GPU-L1/RAM-L2 production gate with MTP off."
}

length=""
while (( $# )); do
  case "$1" in
    --length)
      (( $# >= 2 )) || { usage >&2; exit 2; }
      length="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'ERROR: unknown argument %q\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

[[ "$length" == "32768" || "$length" == "65536" ]] || {
  printf 'ERROR: --length must be 32768 or 65536\n' >&2
  exit 2
}

while IFS='=' read -r name _; do
  case "$name" in
    GLM_*|EXL3_*) unset "$name" ;;
  esac
done < <(env)

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_MASK"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$ROOT_DIR"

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
export GLM_DSA_GATHER=1
export GLM_DSA_GATHER_MIN_CTX=32768
export GLM_DSA_GATHER_BOUNDS_CHECK=1
export GLM_MLA_DECODE_EINSUM_FP16=1
export GLM_MLA_DECODE_BMM=1
export GLM_DSA_PREFILL_GATHER=1
export GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=0
export GLM_DECODE_SEGMENT_STATE_COALESCED=1
export GLM_SEG_ASYNC_STAGE=1
export EXL3_GEMV_BSZ1=1
export EXL3_INT8_GEMV=1
export GLM_IDX_RECONSTRUCT=
export GLM_F9_NONSM120_TF32=1
export GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1
export GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC=1
export GLM_PREFILL_PIPELINE=1
export GLM_PREFILL_PIPELINE_GRAPH=0
export GLM_PREFILL_PIPELINE_SYNC_SEGMENT=1
export GLM_IDX_PREFILL_QUERY_TILE=512
export GLM_IDX_PREFILL_KEY_TILE=8192
export GLM_MLA_LATENT_QSUB=16

if [[ "$length" == "65536" ]]; then
  export GLM_DECODE_SEGMENT_GRAPH=1
  export GLM_IDX_TOPK_CAPTURE_TORCH=1
else
  export GLM_DECODE_SEGMENT_GRAPH=0
  export GLM_IDX_TOPK_CAPTURE_TORCH=0
fi

printf '%s\n' \
  "phase=5" \
  "length=$length" \
  "prompt_tokens=$((length + 1))" \
  "model=$MODEL" \
  "placement=$PLACEMENT" \
  "cuda_visible_devices=$CUDA_VISIBLE_DEVICES" \
  "cache_quant=Q8" \
  "mtp=off" \
  "partial_prompt_cache=off" \
  "outer_graph=$GLM_DECODE_SEGMENT_GRAPH"

cd "$ROOT_DIR"
exec /home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_host_l2_phase5_production.py \
  --model "$MODEL" \
  --placement "$PLACEMENT" \
  --prompt-tokens "$((length + 1))" \
  --n-warm 4 \
  --n-meas 48 \
  --max-chunk 2048 \
  --reserve 0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25 \
  --staging-pages 16
