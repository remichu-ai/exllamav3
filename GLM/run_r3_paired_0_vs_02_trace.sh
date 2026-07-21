#!/bin/bash
# Compare steady cuda:0 graph + cuda:2 eager against the same cuda:0 graph
# followed by cuda:2 graph, with one-token stage tracing on layers 59-67.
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
export GLM_PREFILL_PIPELINE=1
export GLM_PREFILL_PIPELINE_GRAPH=0
export GLM_F9_NONSM120_TF32=1
export GLM_IDX_TOPK_CAPTURE_TORCH=1

exec /home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_same_prefix_segment_graph.py \
  --output /home/remichu/logs/glm-r3-paired-0-vs-02-trace.json \
  --teacher-tokens 1 \
  --paired-reference-graph-devices 0 \
  --paired-candidate-graph-devices 0,2 \
  --trace-replay-state \
  --trace-graph-layers 59,60,61,62,63,64,65,66,67 \
  --tensor-p \
  --compare-topk
