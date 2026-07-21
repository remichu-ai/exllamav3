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
export GLM_IDX_TOPK_CAPTURE_TORCH="${GLM_IDX_TOPK_CAPTURE_TORCH:-1}"
export GLM_DECODE_SEGMENT_GRAPH="${GLM_DECODE_SEGMENT_GRAPH:-1}"
export GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1
export GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC="${GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC:-1}"
export GLM_DECODE_SEGMENT_STATE_COALESCED="${GLM_DECODE_SEGMENT_STATE_COALESCED:-1}"
export GLM_SEG_ASYNC_STAGE="${GLM_SEG_ASYNC_STAGE:-1}"
export GLM_DSA_GATHER=1
export GLM_DSA_GATHER_MIN_CTX=32768
export GLM_DSA_GATHER_BOUNDS_CHECK=1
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
export GLM_PREFILL_PIPELINE_GRAPH=0
export GLM_PREFILL_PIPELINE_SYNC_SEGMENT=1
export GLM_F9_NONSM120_TF32=1

model="${GLM_FAST_MODEL:-/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8}"
length="${GLM_FAST_LENGTH:-65536}"
cache_size="${GLM_FAST_CACHE_SIZE:-86016}"

extra_args=()
if [[ "${GLM_64K_NATURAL_TEXT:-0}" == "1" ]]; then
  extra_args+=(--natural_text)
fi

exec /home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/bench_step3_decode_vs_ctx.py \
  -m "$model" \
  --lengths "$length" \
  --cache_size "$cache_size" \
  --n_warm "${GLM_64K_N_WARM:-4}" \
  --n_meas "${GLM_64K_N_MEAS:-48}" \
  --max_chunk "${GLM_64K_MAX_CHUNK:-2048}" \
  --reserve "${GLM_64K_RESERVE:-0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25}" \
  --placement_yaml "${GLM_64K_PLACEMENT_YAML:-GLM/glm5_2_placement_8gpu_3p1_64k_cache_balanced.yaml}" \
  --tensor_p \
  --sparse_only \
  --single_seq_contig_latent_cache \
  "${extra_args[@]}"
