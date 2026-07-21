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
export GLM_MTP_TV_EXTEND=1
export GLM_MTP_TV_GRAPH=0
export GLM_MTP_TV_INDEXER_FULL_SCORE=1
export GLM_MTP_VERIFY_MOE_TEMP_ROWS=128
export GLM_MTP_VERIFY_MOE_BATCH=1
export GLM_TARGET_VERIFY_FUSED=0
export GLM_MTP_TV_BMM_ATTN=0
export GLM_PREFILL_PIPELINE=0
export GLM_F9_NONSM120_TF32=1
export EXL3_GEMV_BSZ1=1
export EXL3_INT8_GEMV=1

RAW_DRAFT="${RAW_DRAFT:-/mnt/nvme2n1/gallama2/models/GLM-5.2-speculator.dspark}"
QUANT_DRAFT="${QUANT_DRAFT:-/mnt/nvme2n1/gallama2/models/GLM-5.2-DSpark-exl3-8bit-mul1-markov-bf16}"

cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2

exec /home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_dspark_quant_validation.py \
  --target /mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1 \
  --raw-draft "$RAW_DRAFT" \
  --quant-draft "$QUANT_DRAFT" \
  --placement-yaml GLM/glm5_2_placement_8gpu_3bpw.yaml \
  --reserve 8,8,2,1,1,1,1,1 \
  --draft-device cuda:0 \
  --length 256 \
  --second-length 192 \
  --new-tokens 24 \
  --max-chunk 256 \
  --cache-tokens 32768 \
  --top-k 32 \
  --natural-text
