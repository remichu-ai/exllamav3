#!/usr/bin/env bash
# A/B: RMSNorm fused residual-in (ddd9a99) ON vs OFF on GLM-5.2 16k sparse.
# Same production fast-iterate config; only GLM_DISABLE_RESIDUAL_FUSION toggles.
# Per AGENTS.md: report prefill AND decode, gate on coherent generation.
set -u
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2

BASE_ENV=(
  CUDA_DEVICE_ORDER=PCI_BUS_ID
  CUDA_VISIBLE_DEVICES=0,6,7,2,1
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
  GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2
  GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1
  GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0
  GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1
  GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 GLM_DECODE_SEGMENT_GRAPH=1
  GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 GLM_MLA_DECODE_EINSUM_FP16=1
  GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512
  GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1
  GLM_IDX_RECONSTRUCT=wq_b
  GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 GLM_F9_NONSM120_TF32=1
)

PY=/home/remichu/miniconda3/envs/exl_glm/bin/python
COMMON=( -u GLM/bench_step3_decode_vs_ctx.py
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0
  --lengths 16384 --n_warm 4 --n_meas 48 --max_chunk 2048
  --reserve 16,16,5,2,2
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
  --tensor_p --sparse_only )

run () {
  local tag=$1; shift
  local logfile=/home/remichu/logs/glm_rmsnorm_ab_${tag}_16k_20260709.log
  echo "===== [$tag] starting $(date +%H:%M:%S) -> $logfile ====="
  env "${BASE_ENV[@]}" "$@" "$PY" "${COMMON[@]}" 2>&1 | tee "$logfile" \
    | grep -E "prefill|decode|gen:|TTFT|tok/s|context|error|Error|Traceback|assert|Assert" || true
  echo "===== [$tag] done $(date +%H:%M:%S) ====="
}

echo "############ A: RMSNorm residual fusion ON (default) ############"
run "fusion_on"

echo ""
echo "############ B: RMSNorm residual fusion OFF (GLM_DISABLE_RESIDUAL_FUSION=1) ############"
run "fusion_off" GLM_DISABLE_RESIDUAL_FUSION=1

echo ""
echo "############ A/B COMPLETE $(date +%H:%M:%S) ############"
echo "Logs: /home/remichu/logs/glm_rmsnorm_ab_{fusion_on,fusion_off}_16k_20260709.log"
