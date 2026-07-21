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
export GLM_DECODE_SEGMENT_GRAPH="${GLM_DECODE_SEGMENT_GRAPH:-0}"
export GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1
export GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC="${GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC:-1}"
export GLM_DSA_GATHER=1
export GLM_DSA_GATHER_MIN_CTX="${GATHER_MIN_CTX:-32768}"
export GLM_DSA_GATHER_BOUNDS_CHECK="${GLM_DSA_GATHER_BOUNDS_CHECK:-1}"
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
export GLM_PREFILL_PIPELINE_GRAPH="${GLM_PREFILL_PIPELINE_GRAPH:-0}"
export GLM_PREFILL_PIPELINE_SYNC_SEGMENT=1
export GLM_MTP_PREFILL_PIPELINE="${GLM_MTP_PREFILL_PIPELINE:-0}"
export GLM_F9_NONSM120_TF32=1

export GLM_MTP_GENERIC_VERIFY=1
export GLM_MTP_DRAFT_ONLY_VERIFY=0
export GLM_MTP_FORCE_REJECT=0
export GLM_MTP_TV_EXTEND=1
export GLM_MTP_TV_GRAPH="${GLM_MTP_TV_GRAPH:-0}"
export GLM_MTP_TV_GRAPH_SPARSE="${GLM_MTP_TV_GRAPH_SPARSE:-0}"
export GLM_MTP_TV_GRAPH_SPLIT="${GLM_MTP_TV_GRAPH_SPLIT:-0}"
export GLM_MTP_TV_TOPK_CAPTURE_TORCH="${GLM_MTP_TV_TOPK_CAPTURE_TORCH:-0}"
export GLM_MTP_TV_INDEXER_FULL_SCORE="${GLM_MTP_TV_INDEXER_FULL_SCORE:-0}"
export GLM_IDX_TOPK_CAPTURE_TORCH="${GLM_IDX_TOPK_CAPTURE_TORCH:-0}"
export GLM_MTP_TV_GRAPH_DEBUG="${GLM_MTP_TV_GRAPH_DEBUG:-0}"
export GLM_MTP_FAST_ACCEPT=1
export GLM_MTP_VERIFY_MOE_BATCH=1

MODEL_DIR="${MODEL_DIR:-/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1}"
MTP_MODEL_DIR="${MTP_MODEL_DIR:-/mnt/nvme2n1/gallama2/models/GLM-5.2-MTP-exl3-3.0bpw-mul1-fp16-fusion}"
LENGTHS="${LENGTHS:-65536}"
N_WARM="${N_WARM:-4}"
N_MEAS="${N_MEAS:-48}"
MAX_CHUNK="${MAX_CHUNK:-2048}"
NUM_DRAFT_TOKENS="${NUM_DRAFT_TOKENS:-2}"
MTP_DEVICE="${MTP_DEVICE:-cuda:0}"
MTP_CACHE_QUANT="${MTP_CACHE_QUANT:-}"

prompt_args=(--natural_text)
if [[ "${CODE_TEXT:-0}" == "1" ]]; then
  prompt_args=(--code_text)
elif [[ "${NATURAL_TEXT:-1}" == "0" ]]; then
  prompt_args=()
fi

extra_args=()
if [[ "${MTP_TV_GRAPH_AB:-0}" == "1" ]]; then
  extra_args+=(--mtp_tv_graph_ab)
fi
if [[ "${MTP_FULL_SEGMENT_GRAPH_AB:-0}" == "1" ]]; then
  extra_args+=(--mtp_full_segment_graph_ab)
fi
if [[ "${MTP_SROW_SCORE_AB:-0}" == "1" ]]; then
  extra_args+=(--mtp_srow_score_ab)
fi
if [[ "${SINGLE_SEQ_CONTIG_LATENT_CACHE:-0}" == "1" ]]; then
  extra_args+=(--single_seq_contig_latent_cache)
fi
if [[ -n "$MTP_CACHE_QUANT" ]]; then
  extra_args+=(--mtp_cache_quant "$MTP_CACHE_QUANT")
fi

exec /home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/bench_step3_decode_vs_ctx.py \
  -m "$MODEL_DIR" \
  --lengths "$LENGTHS" \
  --n_warm "$N_WARM" \
  --n_meas "$N_MEAS" \
  --max_chunk "$MAX_CHUNK" \
  --reserve 4,4,1,0.5,0.5,0.5,0.5,0.5 \
  --placement_yaml GLM/glm5_2_placement_8gpu_3bpw_64k.yaml \
  --tensor_p \
  --sparse_only \
  --mtp \
  --mtp_model_dir "$MTP_MODEL_DIR" \
  --mtp_device "$MTP_DEVICE" \
  --num_draft_tokens "$NUM_DRAFT_TOKENS" \
  "${prompt_args[@]}" \
  "${extra_args[@]}"
