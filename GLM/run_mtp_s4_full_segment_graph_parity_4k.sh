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
export GLM_B12X_DECODE_GRAPH=1
export GLM_IDX_DECODE_GRAPH=1
export GLM_IDX_SCORE_KERNEL=0
export GLM_IDX_SCORE_GRAPH=0
export GLM_IDX_TOPK_KERNEL=0
export GLM_IDX_TOPK_CAPTURE_TORCH=1
export GLM_DECODE_SEGMENT_GRAPH=1
export GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1
export GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC=1
export GLM_DECODE_SEGMENT_GRAPH_DEBUG=1
export GLM_MTP_FULL_SEGMENT_VERIFY_GRAPH=1
export GLM_DSA_GATHER=1
export GLM_DSA_GATHER_MIN_CTX=2048
export GLM_DSA_GATHER_BOUNDS_CHECK=1
export GLM_MLA_DECODE_EINSUM_FP16=1
export GLM_MLA_DECODE_BMM=1
export GLM_DSA_PREFILL_GATHER=1
export GLM_IDX_PREFILL_QUERY_TILE=512
export GLM_IDX_PREFILL_KEY_TILE=8192
export GLM_MLA_LATENT_QSUB=16
export GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=0
export EXL3_GEMV_BSZ1=1
export EXL3_INT8_GEMV=1
export EXL_BSM_F_THRESHOLD=5
export GLM_IDX_RECONSTRUCT=
export GLM_PREFILL_PIPELINE=0
export GLM_F9_NONSM120_TF32=1

export GLM_MTP_TV_GRAPH=0
export GLM_MTP_TV_EXTEND=1
export GLM_MTP_TV_INDEXER_FULL_SCORE=1
export GLM_MTP_TV_INDEXER_SCORE_KERNEL=1
export GLM_MTP_VERIFY_MOE_BATCH=1
export GLM_MTP_VERIFY_MOE_BATCH_CAPTURE=1

OUTPUT="${OUTPUT:-/home/remichu/logs/glm-mtp-s4-full-segment-parity4k-20260712.json}"

exec /home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_mtp_s4_full_segment_graph_parity.py \
  -m /mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1 \
  --context-tokens 4096 \
  --windows 8 \
  --advances 4,1,3,2,4,2,1,3 \
  --max-chunk 2048 \
  --reserve 4,4,1,0.5,0.5,0.5,0.5,0.5 \
  --placement-yaml GLM/glm5_2_placement_8gpu_3bpw_64k.yaml \
  --tensor-p \
  --output "$OUTPUT"
