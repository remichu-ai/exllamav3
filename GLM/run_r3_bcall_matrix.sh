#!/bin/bash
# R3 same-prefix probe: per-device isolation with captured torch.topk
# (GLM_IDX_TOPK_CAPTURE_TORCH=1). Environment replicates the 2026-07-10
# glm-r3-canonical-topk-256 artifact exactly, minus GLM_IDX_TOPK_CANONICAL_ORDER
# (torch.topk is canonical by construction), plus the capture-torch flag.
set -euo pipefail
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2

export PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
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
export GLM_IDX_SCORE_KERNEL=1
export GLM_IDX_SCORE_GRAPH=1
export GLM_IDX_TOPK_KERNEL=1
export GLM_IDX_TOPK_BACKEND=exl
export GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1
export GLM_DSA_GATHER=1
export GLM_DSA_GATHER_MIN_CTX=32768
export GLM_MLA_DECODE_EINSUM_FP16=1
export GLM_DSA_PREFILL_GATHER=1
export GLM_IDX_PREFILL_QUERY_TILE=512
export GLM_IDX_PREFILL_KEY_TILE=8192
export GLM_MLA_LATENT_QSUB=16
export EXL3_GEMV_BSZ1=1
export GLM_IDX_RECONSTRUCT=wq_b
# Prefill pipeline OFF: at HEAD the reworked pipeline has only been validated
# on the 8-GPU 3.0bpw 64k config; with it on, this 5-GPU probe's eager
# reference prefill is corrupt (teacher NLL 11.95 vs 2.165 historical).
# The probe localizes DECODE graph drift; prefill just has to be correct.
export GLM_PREFILL_PIPELINE=1
export GLM_PREFILL_PIPELINE_GRAPH=0
export GLM_F9_NONSM120_TF32=1

export GLM_IDX_TOPK_CAPTURE_TORCH=1

exec /home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_same_prefix_segment_graph.py \
  --output /home/remichu/logs/glm-r3-bcall-matrix.json \
  --isolate-segment-devices 0,1,2,3,4 \
  --graph-devices 0,1 \
  --bc-control-devices 0,1,2,3,4 \
  --repeat-bc-control-passes 1 \
  --tensor-p \
  --compare-topk
