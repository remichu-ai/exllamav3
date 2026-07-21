#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
LOG_DIR=/home/remichu/logs
DEPTHS="${DEPTHS:-1,2,3}"
LOG_TAG="${LOG_TAG:-}"
if [[ -n "$LOG_TAG" ]]; then
  LOG_TAG="-$LOG_TAG"
fi
cd "$ROOT"
mkdir -p "$LOG_DIR"

common_env=(
  LENGTHS=32768
  GATHER_MIN_CTX=32768
  N_WARM=4
  N_MEAS=128
  NUM_DRAFT_TOKENS="$DEPTHS"
  EXL_BSM_F_THRESHOLD="${EXL_BSM_F_THRESHOLD:-4}"
  GLM_MTP_TV_INDEXER_FULL_SCORE=1
  GLM_MTP_VERIFY_MOE_BATCH_CAPTURE=0
  GLM_DECODE_SEGMENT_GRAPH_DEBUG=0
  GLM_TARGET_VERIFY_FUSED=0
  GLM_MTP_TV_BMM_ATTN=0
  GLM_PREFILL_PIPELINE_GRAPH=1
  GLM_MTP_PREFILL_PIPELINE=1
  GLM_DECODE_SEGMENT_GRAPH=0
)

env "${common_env[@]}" NATURAL_TEXT=1 CODE_TEXT=0 \
  bash GLM/run_3bpw_64k_mtp_d2.sh \
  2>&1 | tee "$LOG_DIR/glm-mtp-depth-sweep32k-natural${LOG_TAG}-20260712.log"

env "${common_env[@]}" NATURAL_TEXT=1 CODE_TEXT=1 \
  bash GLM/run_3bpw_64k_mtp_d2.sh \
  2>&1 | tee "$LOG_DIR/glm-mtp-depth-sweep32k-code${LOG_TAG}-20260712.log"
