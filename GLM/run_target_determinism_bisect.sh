#!/usr/bin/env bash
# Bisect the source of GLM-5.2 target-runtime nondeterminism.
#
# Background: the pure target-only probe (GLM/probe_pure_target_repeat.py) showed
# the target runtime is ITSELF nondeterministic across fresh processes with NO
# MTP involvement. This script runs that probe under several config families to
# localize which subsystem introduces the nondeterminism.
#
# Configs:
#   dense     : GLM_DSA_SPARSE=0, no b12x, no gather  (pure dense BF16 latent)
#   sparse    : GLM_DSA_SPARSE=1 + full guardrail stack, graphs OFF (baseline)
#   recon     : sparse + GLM_IDX_RECONSTRUCT=wq_b (known clean mitigation)
#
# Usage: bash GLM/run_target_determinism_bisect.sh [N] [N_GEN]
set -uo pipefail

REPO=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
PY=/home/remichu/miniconda3/envs/exl_glm/bin/python
N=${1:-5}
N_GEN=${2:-16}
STAMP=$(date +%Y%m%d_%H%M%S)
OUTDIR=/home/remichu/logs
mkdir -p "$OUTDIR"
AGG="$OUTDIR/glm_target_determ_bisect_${STAMP}.log"

COMMON=(
  CUDA_DEVICE_ORDER=PCI_BUS_ID
  CUDA_VISIBLE_DEVICES=0,6,7,2,1
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PYTHONPATH=$REPO
  GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2
  GLM_MLA_MODE=latent
  GLM_MLA_ABSORBED=0
  GLM_MLA_LATENT_QSUB=16
)

DENSE_ENV=("${COMMON[@]}"
  GLM_MLA_DECODE_EINSUM_FP16=1
  GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1
)

SPARSE_ENV=("${COMMON[@]}"
  GLM_MLA_B12X_LATENT=1
  GLM_MLA_B12X_EXTEND=1
  GLM_DSA_SPARSE=1
  GLM_B12X_DECODE_GRAPH=0
  GLM_IDX_DECODE_GRAPH=0
  GLM_IDX_SCORE_KERNEL=1
  GLM_IDX_SCORE_GRAPH=0
  GLM_DSA_GATHER=1
  GLM_DSA_GATHER_MIN_CTX=32768
  GLM_MLA_DECODE_EINSUM_FP16=1
  GLM_DSA_PREFILL_GATHER=1
  GLM_IDX_PREFILL_QUERY_TILE=512
  GLM_IDX_PREFILL_KEY_TILE=8192
  EXL3_GEMV_BSZ1=1
  GLM_PREFILL_PIPELINE=1
  GLM_PREFILL_PIPELINE_GRAPH=0
  GLM_F9_NONSM120_TF32=1
)

RECON_ENV=("${SPARSE_ENV[@]}"
  GLM_IDX_RECONSTRUCT=wq_b
)

run_family() {
  local name="$1"; shift
  local env_array=("$@")
  echo | tee -a "$AGG"
  echo "########## family: $name ##########" | tee -a "$AGG"
  declare -a token0s
  for i in $(seq 0 $((N-1))); do
    RLOG="$OUTDIR/glm_target_bisect_${STAMP}_${name}_r${i}.log"
    env "${env_array[@]}" "$PY" -u "$REPO/GLM/probe_pure_target_repeat.py" \
      -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
      --tensor_p --max_chunk 512 --reserve 16,16,5,2,2 \
      --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
      --n_gen "$N_GEN" \
      > "$RLOG" 2>&1
    t0=$(grep -m1 '^token0' "$RLOG" | sed 's/.*: //')
    gen=$(grep -m1 '^gen_ids' "$RLOG" | sed 's/.*: //')
    echo "[$name] run $i token0=$t0 gen=$gen" | tee -a "$AGG"
    token0s+=("$t0")
  done
  uniq=$(printf '%s\n' "${token0s[@]}" | sort -u | tr '\n' ' ')
  if [ "$(printf '%s\n' "${token0s[@]}" | sort -u | wc -l)" -eq 1 ]; then
    echo "[$name] RESULT: STABLE (token0=$uniq)" | tee -a "$AGG"
  else
    echo "[$name] RESULT: UNSTABLE (unique token0: $uniq)" | tee -a "$AGG"
  fi
}

echo "=== target determinism bisection: N=$N N_GEN=$N_GEN stamp=$STAMP ===" | tee "$AGG"
run_family dense    "${DENSE_ENV[@]}"
run_family sparse   "${SPARSE_ENV[@]}"
run_family recon    "${RECON_ENV[@]}"
echo | tee -a "$AGG"
echo "=== bisection complete; aggregate: $AGG ===" | tee -a "$AGG"
