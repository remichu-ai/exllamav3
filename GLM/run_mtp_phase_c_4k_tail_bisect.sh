#!/usr/bin/env bash
set -euo pipefail

for pair in 4,5 6,7; do
  echo "[phase-c-tail-bisect] graph_devs=$pair start=$(date --iso-8601=seconds)"
  GLM_MTP_TV_GRAPH_SPLIT_DEVS="$pair" \
  GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC=0 \
  MTP_TV_GRAPH_AB=1 \
  bash GLM/run_mtp_phase_c_4k.sh
  echo "[phase-c-tail-bisect] graph_devs=$pair complete=$(date --iso-8601=seconds)"
done
