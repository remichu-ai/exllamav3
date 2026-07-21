#!/usr/bin/env bash
# nsys capture of the production eager MTP D3/S=4 32k decode loop.
# Env mirrors run_3bpw_64k_mtp_d2.sh + the Gate-D eager arm overrides
# (f_threshold 5, S-row full-score + fused width-stable score kernel).
set -euo pipefail

ROOT=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
cd "$ROOT"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,6,7,2,1,3,4,5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$ROOT"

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
export GLM_DECODE_SEGMENT_GRAPH=0
export GLM_DSA_GATHER=1
export GLM_DSA_GATHER_MIN_CTX=32768
export GLM_DSA_GATHER_BOUNDS_CHECK=0
export GLM_MLA_DECODE_EINSUM_FP16=1
export GLM_MLA_DECODE_BMM=1
export GLM_DSA_PREFILL_GATHER=1
export GLM_IDX_PREFILL_QUERY_TILE=512
export GLM_IDX_PREFILL_KEY_TILE=8192
export GLM_MLA_LATENT_QSUB=16
export EXL3_GEMV_BSZ1=1
export EXL3_INT8_GEMV=1
export GLM_IDX_RECONSTRUCT=
export GLM_PREFILL_PIPELINE=1
export GLM_PREFILL_PIPELINE_GRAPH=1
export GLM_PREFILL_PIPELINE_SYNC_SEGMENT=1
export GLM_MTP_PREFILL_PIPELINE=1
export GLM_F9_NONSM120_TF32=1

export GLM_MTP_GENERIC_VERIFY=1
export GLM_MTP_DRAFT_ONLY_VERIFY=0
export GLM_MTP_FORCE_REJECT=0
export GLM_MTP_TV_EXTEND=1
export GLM_MTP_TV_GRAPH=0
export GLM_MTP_FAST_ACCEPT=1
export GLM_MTP_VERIFY_MOE_BATCH=1
export GLM_MTP_TV_INDEXER_FULL_SCORE=1
export GLM_MTP_TV_INDEXER_SCORE_KERNEL=1
export GLM_TARGET_VERIFY_FUSED=0
export GLM_MTP_TV_BMM_ATTN=0
export EXL_BSM_F_THRESHOLD=5

OUT="${OUT:-GLM/logs/nsys_mtp_d3_32k_$(date +%Y%m%d_%H%M%S)}"

exec /usr/local/cuda/bin/nsys profile -t cuda,nvtx -s none --cpuctxsw=none \
  -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
  -o "$OUT" \
  /home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/probe_mtp_nsys_profile.py \
  -m /mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1 \
  --mtp_model_dir /mnt/nvme2n1/gallama2/models/GLM-5.2-MTP-exl3-3.0bpw-mul1-fp16-fusion \
  --length 32768 --n_warm 4 --n_meas "${N_MEAS:-48}" --num_draft_tokens 3 \
  --max_chunk 2048 --reserve 4,4,1,0.5,0.5,0.5,0.5,0.5 \
  --placement_yaml GLM/glm5_2_placement_8gpu_3bpw_64k.yaml --tensor_p \
  --natural_text
