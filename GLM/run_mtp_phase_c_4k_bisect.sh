#!/usr/bin/env bash
set -euo pipefail

for half in front tail; do
  if [[ "$half" == "front" ]]; then
    graph_devs="0,1,2,3"
  else
    graph_devs="4,5,6,7"
  fi
  echo "[phase-c-bisect] half=$half graph_devs=$graph_devs start=$(date --iso-8601=seconds)"
  GLM_MTP_TV_GRAPH_SPLIT_DEVS="$graph_devs" \
  GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC=0 \
  MTP_TV_GRAPH_AB=1 \
  bash GLM/run_mtp_phase_c_4k.sh
  echo "[phase-c-bisect] half=$half graph_devs=$graph_devs complete=$(date --iso-8601=seconds)"
done
