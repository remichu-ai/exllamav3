#!/usr/bin/env bash
set -euo pipefail

readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
readonly MODEL="/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8"
readonly PLACEMENT="$ROOT_DIR/GLM/glm5_2_placement_8gpu_3p1_64k_cache_balanced.yaml"
readonly GPU_MASK="0,6,7,2,1,3,4,5"

usage() {
  printf '%s\n' \
    "Usage: bash GLM/run_host_l2_phase6_agentic.sh" \
    "" \
    "Runs the 32k Phase 6 agentic trace, then starts a fresh Python process" \
    "to prove RAM-L2 restart emptiness and the one-call GPU-only rollback."
}

if (( $# )); then
  case "$1" in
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
fi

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
export GLM_DECODE_SEGMENT_GRAPH=0
export GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1
export GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC=1
export GLM_IDX_TOPK_CAPTURE_TORCH=0
export GLM_PREFILL_PIPELINE=1
export GLM_PREFILL_PIPELINE_GRAPH=0
export GLM_PREFILL_PIPELINE_SYNC_SEGMENT=1
export GLM_IDX_PREFILL_QUERY_TILE=512
export GLM_IDX_PREFILL_KEY_TILE=8192
export GLM_MLA_LATENT_QSUB=16

printf '%s\n' \
  "phase=6" \
  "context=32768" \
  "shared_prefix=24576" \
  "model=$MODEL" \
  "placement=$PLACEMENT" \
  "cuda_visible_devices=$CUDA_VISIBLE_DEVICES" \
  "cache_quant=Q8" \
  "mtp=off (target-only Phase 6 boundary)" \
  "partial_prompt_cache=off" \
  "outer_graph=$GLM_DECODE_SEGMENT_GRAPH"

cd "$ROOT_DIR"
PYTHON=/home/remichu/miniconda3/envs/exl_glm/bin/python

"$PYTHON" -u GLM/probe_host_l2_phase6_agentic.py
"$PYTHON" -u GLM/probe_host_l2_phase6_agentic.py --restart-check
