#!/usr/bin/env bash
set -euo pipefail

# Phase B from RECOMMENDATION_MTP_D2_SPEED_WIN_2026-07-11.md:
# three fresh-process 64k acceptance runs per workload. Each invocation of the
# underlying runner measures a same-session non-MTP control before matched-head
# MTP D2, so ambient/power variation does not contaminate the speed comparison.

runs="${RUNS:-3}"
n_meas="${N_MEAS:-512}"

for workload in natural code; do
  for run in $(seq 1 "$runs"); do
    echo "[phase-b] workload=$workload run=$run/$runs start=$(date --iso-8601=seconds)"
    if [[ "$workload" == "code" ]]; then
      CODE_TEXT=1 NATURAL_TEXT=0 \
      LENGTHS=65536 N_WARM=4 N_MEAS="$n_meas" MAX_CHUNK=2048 \
      GATHER_MIN_CTX=32768 NUM_DRAFT_TOKENS=2 \
      bash GLM/run_3bpw_64k_mtp_d2.sh
    else
      CODE_TEXT=0 NATURAL_TEXT=1 \
      LENGTHS=65536 N_WARM=4 N_MEAS="$n_meas" MAX_CHUNK=2048 \
      GATHER_MIN_CTX=32768 NUM_DRAFT_TOKENS=2 \
      bash GLM/run_3bpw_64k_mtp_d2.sh
    fi
    echo "[phase-b] workload=$workload run=$run/$runs complete=$(date --iso-8601=seconds)"
  done
done
