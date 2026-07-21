#!/usr/bin/env bash
set -o pipefail

cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 || exit 1

LOG="GLM/logs/glm_mtp_target_fresh_process_matrix_20260706.log"
mkdir -p GLM/logs

{
  echo "===== GLM MTP target fresh-process sparse/dense matrix $(date -Is) ====="

  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export CUDA_VISIBLE_DEVICES=0,6,7,2,1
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
    GLM/probe_mtp_target_recompute_oracle.py
    --tensor_p
    --max_chunk 512
    --num_tokens 14
    --repeats 1
    --reserve 16,16,5,2,2
    --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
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

    for r in 0 1 2; do
      echo "----- ${case_name} fresh_run=${r} start $(date -Is) -----"
      if [[ "${mode}" == "cached" ]]; then
        "${PY}" -u "${COMMON[@]}" --mode cached --zero_target_cache
      else
        "${PY}" -u "${COMMON[@]}" --mode recompute
      fi
      local rc=$?
      echo "----- ${case_name} fresh_run=${r} exit=${rc} end $(date -Is) -----"
      if [[ ${rc} -ne 0 ]]; then
        echo "CASE ${case_name} failed with rc=${rc}; continuing matrix"
      fi
    done
  }

  run_case sparse_recompute recompute 1
  run_case sparse_cached cached 1
  run_case dense_recompute recompute 0
  run_case dense_cached cached 0

  echo "===== matrix complete $(date -Is) ====="
} 2>&1 | tee -a "${LOG}"
