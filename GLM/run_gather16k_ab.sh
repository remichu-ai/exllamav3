#!/bin/bash
# A/B: 16k sparse decode, mask path (GLM_DSA_GATHER_MIN_CTX=32768, production)
# vs gathered top-k attention (GLM_DSA_GATHER_MIN_CTX=16384).
# Exact no-5090 7-GPU production stack; RTX 5090 (physical 7) excluded.
set -uo pipefail
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,6,2,1,3,4,5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export EXL3_GEMV_BSZ1=${EXL3_GEMV_BSZ1:-1}
export GLM_B12X_DECODE_GRAPH=1
export GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2
export GLM_DECODE_SEGMENT_GRAPH=1
export GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1
export GLM_DSA_GATHER=1
export GLM_DSA_PREFILL_GATHER=1
export GLM_DSA_SPARSE=1
export GLM_F9_NONSM120_TF32=1
export GLM_IDX_DECODE_GRAPH=1
export GLM_IDX_PREFILL_KEY_TILE=8192
export GLM_IDX_PREFILL_QUERY_TILE=512
export GLM_IDX_RECONSTRUCT=wq_b
export GLM_IDX_SCORE_GRAPH=1
export GLM_IDX_SCORE_KERNEL=1
export GLM_IDX_TOPK_KERNEL=1
export GLM_MLA_ABSORBED=0
export GLM_MLA_B12X_EXTEND=1
export GLM_MLA_B12X_LATENT=1
export GLM_MLA_DECODE_EINSUM_FP16=1
export GLM_MLA_LATENT_QSUB=16
export GLM_MLA_MODE=latent
export GLM_PREFILL_PIPELINE=1
export GLM_PREFILL_PIPELINE_GRAPH=1

PY=/home/remichu/miniconda3/envs/exl_glm/bin/python
N_MEAS=${N_MEAS:-48}

# legs: MINCTX:CONTIG
#  32768:1 = production baseline (mask path, contig)
#  16384:0 = gather at 16k, paged (the 32k-validated gather shape; contig+gather
#            asserts OOB: latent[sel] gathers a host-length-sliced contig view
#            under the segment graph, mla.py:3641)
#  32768:0 = mask path without contig (attribution leg)
for LEG in ${LEGS:-32768:1 16384:0 32768:0}; do
  MINCTX=${LEG%:*}
  CONTIG=${LEG#*:}
  echo ""
  echo "=========================================================================="
  echo "[A/B] GLM_DSA_GATHER_MIN_CTX=$MINCTX GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=$CONTIG"
  echo "=========================================================================="
  GLM_DSA_GATHER_MIN_CTX=$MINCTX GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=$CONTIG \
  $PY GLM/bench_step3_decode_vs_ctx.py \
    -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
    --lengths 16384 --n_warm 4 --n_meas "$N_MEAS" --max_chunk 2048 \
    --reserve 16,16,5,2,2,2,2 --sparse_only \
    --placement_yaml GLM/glm5_2_placement_7gpu_no5090_2p25.yaml --tensor_p
done
