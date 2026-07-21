#!/usr/bin/env bash
# Run the pure target-only probe in N fresh processes and report agreement.
#
# Implements best-next-action #1 of MTP_TARGET_ALLOCATOR_ISSUE_2026-07-07.md:
# establish whether the target runtime itself is deterministic across fresh
# processes with NO MTP involvement whatsoever.
#
# Usage: bash GLM/run_pure_target_repeat.sh [N] [N_GEN]
set -uo pipefail

REPO=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
PY=/home/remichu/miniconda3/envs/exl_glm/bin/python
N=${1:-10}
N_GEN=${2:-16}
STAMP=$(date +%Y%m%d_%H%M%S)
OUTDIR=/home/remichu/logs
mkdir -p "$OUTDIR"
AGG="$OUTDIR/glm_pure_target_repeat_${STAMP}.log"

# Base env — the guardrail runtime from the issue (graphs OFF to remove graph
# confounders, same as the narrow MTP probes).
ENV0=(
  CUDA_DEVICE_ORDER=PCI_BUS_ID
  CUDA_VISIBLE_DEVICES=0,6,7,2,1
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PYTHONPATH=$REPO
  GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2
  GLM_MLA_MODE=latent
  GLM_MLA_B12X_LATENT=1
  GLM_MLA_B12X_EXTEND=1
  GLM_DSA_SPARSE=1
  GLM_MLA_ABSORBED=0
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
  GLM_MLA_LATENT_QSUB=16
  EXL3_GEMV_BSZ1=1
  GLM_PREFILL_PIPELINE=1
  GLM_PREFILL_PIPELINE_GRAPH=0
  GLM_F9_NONSM120_TF32=1
)

echo "=== pure target-only repeat: N=$N N_GEN=$N_GEN ===" | tee "$AGG"
echo "stamp: $STAMP" | tee -a "$AGG"
echo "env: ${ENV0[*]}" | tee -a "$AGG"

declare -a token0s
for i in $(seq 0 $((N-1))); do
  RLOG="$OUTDIR/glm_pure_target_repeat_${STAMP}_r${i}.log"
  echo | tee -a "$AGG"
  echo "--- run $i -> $RLOG ---" | tee -a "$AGG"
  env "${ENV0[@]}" "$PY" -u "$REPO/GLM/probe_pure_target_repeat.py" \
    -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
    --tensor_p --max_chunk 512 --reserve 16,16,5,2,2 \
    --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
    --n_gen "$N_GEN" \
    > "$RLOG" 2>&1
  t0=$(grep -m1 '^token0' "$RLOG" | sed 's/.*: //')
  gen=$(grep -m1 '^gen_ids' "$RLOG" | sed 's/.*: //')
  echo "run $i token0=$t0 gen=$gen" | tee -a "$AGG"
  token0s+=("$t0")
done

echo | tee -a "$AGG"
echo "=== summary ===" | tee -a "$AGG"
# unique token0 values
uniq_t0=$(printf '%s\n' "${token0s[@]}" | sort -u | tr '\n' ' ')
echo "unique token0 values: $uniq_t0" | tee -a "$AGG"
if [ "$(printf '%s\n' "${token0s[@]}" | sort -u | wc -l)" -eq 1 ]; then
  echo "RESULT: STABLE — target runtime deterministic across $N fresh processes." | tee -a "$AGG"
else
  echo "RESULT: UNSTABLE — target runtime itself nondeterministic; MTP perturbation hypothesis is misframed." | tee -a "$AGG"
fi
echo "aggregate log: $AGG" | tee -a "$AGG"
