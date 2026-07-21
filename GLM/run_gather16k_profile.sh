#!/bin/bash
# Nsight profile of the gather+contig 16k decode config (GLM_DSA_GATHER_MIN_CTX=16384,
# contig-gather bucket fix in working tree). Mirrors the N1 shared-state profile shape.
set -uo pipefail
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,6,2,1,3,4,5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export EXL3_GEMV_BSZ1=1
export GLM_B12X_DECODE_GRAPH=1
export GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2
export GLM_DECODE_SEGMENT_GRAPH=1
export GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1
export GLM_DECODE_SEGMENT_STATE_SHARED=1
export GLM_DSA_GATHER=1
export GLM_DSA_GATHER_MIN_CTX=16384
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
export GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1
export GLM_PREFILL_PIPELINE=1
export GLM_PREFILL_PIPELINE_GRAPH=1

PY=/home/remichu/miniconda3/envs/exl_glm/bin/python
OUT=GLM/logs/nsys_gather16k_contigfix_20260710

nsys profile -t cuda,nvtx -s none --cpuctxsw=none -c cudaProfilerApi \
  --capture-range-end=stop --cuda-graph-trace=node -o "$OUT" --force-overwrite true \
  $PY GLM/probe_nsys_profile.py \
    -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
    --length 16384 --n_warm 2 --n_meas 12 --warm_new_tokens 4 --max_chunk 2048 \
    --reserve 16,16,5,2,2,2,2 \
    --placement_yaml GLM/glm5_2_placement_7gpu_no5090_2p25.yaml --tensor_p --sparse

nsys export --type sqlite --force-overwrite true -o "${OUT}.sqlite" "${OUT}.nsys-rep"
echo EXPORT_DONE
