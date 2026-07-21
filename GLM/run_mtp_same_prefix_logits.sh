#!/usr/bin/env bash
set -o pipefail

cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 || exit 1

LOG="${LOG:-GLM/logs/glm_mtp_same_prefix_logits_20260706.log}"
MODEL_DIR="${MODEL_DIR:-/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0}"
MODEL_LABEL="${MODEL_LABEL:-2.25bpw}"
REPEATS="${REPEATS:-3}"
PREFIX_CASES="${PREFIX_CASES:-all}"
VISIBLE_DEVICES="${VISIBLE_DEVICES:-0,6,7,2,1}"
RESERVE="${RESERVE:-16,16,5,2,2}"
PLACEMENT_YAML="${PLACEMENT_YAML:-GLM/glm5_2_placement_5gpu_f7_tensorp.yaml}"
mkdir -p GLM/logs

{
  echo "===== GLM MTP same-prefix logit matrix $(date -Is) ====="
  echo "MODEL_DIR=${MODEL_DIR}"
  echo "MODEL_LABEL=${MODEL_LABEL}"
  echo "REPEATS=${REPEATS}"
  echo "PREFIX_CASES=${PREFIX_CASES}"
  echo "VISIBLE_DEVICES=${VISIBLE_DEVICES}"
  echo "RESERVE=${RESERVE}"
  echo "PLACEMENT_YAML=${PLACEMENT_YAML}"

  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export CUDA_VISIBLE_DEVICES="${VISIBLE_DEVICES}"
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
  export GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2

  export GLM_MLA_MODE=latent
  export GLM_MLA_ABSORBED=0
  export GLM_B12X_DECODE_GRAPH=1
  export GLM_IDX_DECODE_GRAPH=1
  export GLM_IDX_SCORE_KERNEL=1
  export GLM_IDX_SCORE_GRAPH=1
  export GLM_DSA_GATHER_MIN_CTX=32768
  export GLM_MLA_DECODE_EINSUM_FP16=1
  export GLM_IDX_PREFILL_QUERY_TILE=512
  export GLM_IDX_PREFILL_KEY_TILE=8192
  export GLM_MLA_LATENT_QSUB=16
  export EXL3_GEMV_BSZ1=0
  export GLM_PREFILL_PIPELINE=0
  export GLM_PREFILL_PIPELINE_GRAPH=0
  export GLM_F9_NONSM120_TF32=1

  PY=/home/remichu/miniconda3/envs/exl_glm/bin/python
  COMMON=(
    GLM/probe_mtp_same_prefix_logits.py
    -m "${MODEL_DIR}"
    --model_label "${MODEL_LABEL}"
    --tensor_p
    --max_chunk 512
    --repeats "${REPEATS}"
    --prefix_cases "${PREFIX_CASES}"
    --reserve "${RESERVE}"
    --placement_yaml "${PLACEMENT_YAML}"
  )

  run_case() {
    local case_name="$1"
    local mode="$2"
    local sparse="$3"
    echo "===== CASE ${case_name} mode=${mode} sparse=${sparse} $(date -Is) ====="
    if [[ "${sparse}" == "1" ]]; then
      export GLM_MLA_B12X_LATENT=1
      export GLM_MLA_B12X_EXTEND=1
      export GLM_DSA_SPARSE=1
      export GLM_DSA_GATHER=1
      export GLM_DSA_PREFILL_GATHER=1
    else
      export GLM_MLA_B12X_LATENT=0
      export GLM_MLA_B12X_EXTEND=0
      export GLM_DSA_SPARSE=0
      export GLM_DSA_GATHER=0
      export GLM_DSA_PREFILL_GATHER=0
    fi

    if [[ "${mode}" == "cached" ]]; then
      "${PY}" -u "${COMMON[@]}" --mode cached --runtime_case "${case_name}" --zero_target_cache
    else
      "${PY}" -u "${COMMON[@]}" --mode recompute --runtime_case "${case_name}"
    fi
    local rc=$?
    echo "===== CASE ${case_name} exit=${rc} $(date -Is) ====="
    if [[ ${rc} -ne 0 ]]; then
      echo "CASE ${case_name} failed with rc=${rc}; continuing matrix"
    fi
  }

  run_case sparse_recompute recompute 1
  run_case sparse_cached cached 1
  run_case dense_recompute recompute 0
  run_case dense_cached cached 0

  echo "===== same-prefix matrix complete $(date -Is) ====="
} 2>&1 | tee -a "${LOG}"
