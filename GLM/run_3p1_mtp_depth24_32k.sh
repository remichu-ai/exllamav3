#!/usr/bin/env bash
set -euo pipefail

readonly ROOT=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
readonly MODEL=/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8
readonly MTP_MODEL=/mnt/nvme2n1/gallama2/models/GLM-5.2-MTP-exl3-3.1bpw-mul1-hq8-fp16-fusion
readonly PLACEMENT="$ROOT/GLM/glm5_2_placement_8gpu_3p1_q8_256k_fast.yaml"

while IFS='=' read -r name _; do
  case "$name" in
    GLM_*|EXL3_*) unset "$name" ;;
  esac
done < <(env)

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,6,7,2,1,3,4,5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$ROOT"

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
export GLM_IDX_TOPK_CAPTURE_TORCH=0
export GLM_DECODE_SEGMENT_GRAPH=0
export GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1
export GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC=1
export GLM_DECODE_SEGMENT_STATE_COALESCED=1
export GLM_SEG_ASYNC_STAGE=1
export GLM_DSA_GATHER=1
export GLM_DSA_GATHER_MIN_CTX=32768
export GLM_DSA_GATHER_BOUNDS_CHECK=1
export GLM_MLA_DECODE_EINSUM_FP16=1
export GLM_MLA_DECODE_BMM=1
export GLM_DSA_PREFILL_GATHER=1
export GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=0
export GLM_IDX_PREFILL_QUERY_TILE=512
export GLM_IDX_PREFILL_KEY_TILE=8192
export GLM_MLA_LATENT_QSUB=16
export GLM_IDX_RECONSTRUCT=
export GLM_F9_NONSM120_TF32=1
export EXL3_GEMV_BSZ1=1
export EXL3_INT8_GEMV=1

# MTP prompt prefill requires the graph-on pipeline contract. The target-only
# control is still identical to production for decode: exact placement, Q8
# cache, sparse gather, fresh indexer, and outer graph off.
export GLM_PREFILL_PIPELINE=1
export GLM_PREFILL_PIPELINE_GRAPH=1
export GLM_PREFILL_PIPELINE_SYNC_SEGMENT=1
export GLM_MTP_PREFILL_PIPELINE=1

export GLM_MTP_GENERIC_VERIFY=1
export GLM_MTP_DRAFT_ONLY_VERIFY=0
export GLM_MTP_FORCE_REJECT=0
export GLM_MTP_TV_EXTEND=1
export GLM_MTP_TV_GRAPH=0
export GLM_MTP_FULL_SEGMENT_VERIFY_GRAPH=0
export GLM_MTP_FAST_ACCEPT=1
export GLM_MTP_VERIFY_MOE_BATCH=1
export GLM_MTP_VERIFY_MOE_BATCH_CAPTURE=0
export GLM_MTP_VERIFY_MOE_TEMP_ROWS=128
export GLM_MTP_TV_INDEXER_FULL_SCORE=1
export GLM_MTP_TV_INDEXER_SCORE_KERNEL=1
export GLM_MTP_TV_INDEXER_FUSED_SCORE_ROWS=1
export GLM_TARGET_VERIFY_FUSED=0
export GLM_MTP_TV_BMM_ATTN=0

# D4 produces an S5 target window. Keep both S3 and S5 below the atomic/fused
# MoE cutoff so this tests the grouped verifier schedule requested by the user.
export EXL_BSM_F_THRESHOLD=6

case "${PROMPT_KIND:-creative}" in
  code) prompt_args=(--code_task) ;;
  creative) prompt_args=(--creative_text) ;;
  *)
    printf 'PROMPT_KIND must be code or creative (got %s)\n' "$PROMPT_KIND" >&2
    exit 2
    ;;
esac

cd "$ROOT"
exec /home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/bench_step3_decode_vs_ctx.py \
  -m "$MODEL" \
  --lengths 32768 \
  --cache_size 33024 \
  --n_warm 4 \
  --n_meas "${N_MEAS:-128}" \
  --max_chunk 2048 \
  --reserve 0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25 \
  --placement_yaml "$PLACEMENT" \
  --tensor_p \
  --sparse_only \
  --cache_quant 8,8 \
  --mtp \
  --mtp_model_dir "$MTP_MODEL" \
  --mtp_device cuda:1 \
  --num_draft_tokens 2,4 \
  "${prompt_args[@]}"
