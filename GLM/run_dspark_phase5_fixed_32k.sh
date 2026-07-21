#!/usr/bin/env bash
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,6,7,2,1,3,4,5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2

export GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2
export GLM_MLA_MODE=latent
export GLM_MLA_B12X_LATENT=1
export GLM_MLA_B12X_EXTEND=1
export GLM_DSA_SPARSE=1
export GLM_MLA_ABSORBED=0
export GLM_B12X_DECODE_GRAPH=0
export GLM_IDX_DECODE_GRAPH=0
export GLM_IDX_SCORE_KERNEL=0
export GLM_IDX_SCORE_GRAPH=0
export GLM_IDX_TOPK_KERNEL=0
export GLM_DECODE_SEGMENT_GRAPH=0
export GLM_DSA_GATHER=1
export GLM_DSA_GATHER_MIN_CTX=32768
export GLM_DSA_PREFILL_GATHER=1
export GLM_IDX_PREFILL_QUERY_TILE=512
export GLM_IDX_PREFILL_KEY_TILE=8192
export GLM_MLA_LATENT_QSUB=16
export GLM_MLA_DECODE_EINSUM_FP16=1
export GLM_MLA_DECODE_BMM=1
export GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1

export GLM_MTP_TV_EXTEND=1
export GLM_MTP_TV_GRAPH=0
export GLM_MTP_TV_INDEXER_FULL_SCORE=1
export GLM_MTP_VERIFY_MOE_TEMP_ROWS=128
export GLM_MTP_VERIFY_MOE_BATCH=1
export GLM_MTP_VERIFY_MOE_BATCH_CAPTURE=0
export GLM_TARGET_VERIFY_FUSED=0
export GLM_MTP_TV_BMM_ATTN=0
export EXL_BSM_F_THRESHOLD=9

export GLM_PREFILL_PIPELINE=0
export GLM_F9_NONSM120_TF32=1
export EXL3_GEMV_BSZ1=1
export EXL3_INT8_GEMV=1

LENGTHS="${LENGTHS:-32768}"
N_WARM="${N_WARM:-4}"
N_MEAS="${N_MEAS:-64}"
MAX_CHUNK="${MAX_CHUNK:-2048}"
BENCH_MODE="${BENCH_MODE:-sparse}"
DRAFT_MODEL="${DRAFT_MODEL:-/mnt/nvme2n1/gallama2/models/GLM-5.2-DSpark-exl3-8bit-mul1-markov-bf16}"
NUM_DRAFT_TOKENS="${NUM_DRAFT_TOKENS:-7}"
PROMPT_MODE="${PROMPT_MODE:-natural}"

case "$BENCH_MODE" in
  dense)
    export GLM_DSA_SPARSE=0
    export GLM_MLA_B12X_EXTEND=0
    export GLM_DSA_GATHER=0
    export GLM_DSA_PREFILL_GATHER=0
    mode_args=(--dense_only)
    ;;
  sparse)
    mode_args=(--sparse_only)
    ;;
  *)
    echo "BENCH_MODE must be dense or sparse, got: $BENCH_MODE" >&2
    exit 2
    ;;
esac

case "$PROMPT_MODE" in
  natural)
    prompt_args=(--natural_text)
    ;;
  code)
    prompt_args=(--code_text)
    ;;
  padded)
    prompt_args=()
    ;;
  *)
    echo "PROMPT_MODE must be natural, code, or padded, got: $PROMPT_MODE" >&2
    exit 2
    ;;
esac

cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2

exec /home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1 \
  --dflash_model_dir "$DRAFT_MODEL" \
  --num_draft_tokens "$NUM_DRAFT_TOKENS" \
  --lengths "$LENGTHS" \
  --n_warm "$N_WARM" \
  --n_meas "$N_MEAS" \
  --max_chunk "$MAX_CHUNK" \
  --reserve 8,8,2,1,1,1,1,1 \
  --placement_yaml GLM/glm5_2_placement_8gpu_3bpw.yaml \
  --tensor_p \
  "${mode_args[@]}" \
  "${prompt_args[@]}" \
  --single_seq_contig_latent_cache
