#!/usr/bin/env bash
# F7 prefill-pipeline generation A/B probe launcher.
# Matches the 2026-07-11 00:04 "graph-lifecycle-fixed" R2 candidate env exactly
# (safe eager FP32 indexer score + torch top-k tail, inner indexer prefix graph
# on, outer/prefill graphs off), completed-rig 5-GPU F7 tensor-p layout.
set -euo pipefail
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,6,7,2,1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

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
export GLM_IDX_TOPK_BACKEND=exl
export GLM_DECODE_SEGMENT_GRAPH=0
export GLM_DSA_GATHER=1
export GLM_DSA_GATHER_MIN_CTX=32768
export GLM_MLA_DECODE_EINSUM_FP16=1
export GLM_DSA_PREFILL_GATHER=1
export GLM_IDX_PREFILL_QUERY_TILE=512
export GLM_IDX_PREFILL_KEY_TILE=8192
export GLM_MLA_LATENT_QSUB=16
export EXL3_GEMV_BSZ1=1
export GLM_IDX_RECONSTRUCT=wq_b
export GLM_PREFILL_PIPELINE_GRAPH=0
export GLM_PREFILL_PIPELINE_SYNC_SEGMENT=1
export GLM_F9_NONSM120_TF32=1

CTX="${CTX:-65536}"
GEN="${GEN:-192}"
OFFSETS="${OFFSETS:-0}"
OUT="${OUT:-/home/remichu/logs/glm-pipeline-gen-ab.json}"

PYTHONPATH=$PWD /home/remichu/miniconda3/envs/exl_glm/bin/python \
  GLM/probe_pipeline_gen_ab.py \
  --output "$OUT" \
  --context-tokens "$CTX" \
  --gen-tokens "$GEN" \
  --offsets "$OFFSETS" \
  --reserve 8,8,4,1.5,2 \
  --placement-yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor-p
