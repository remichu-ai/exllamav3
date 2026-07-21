#!/bin/bash
# Objective R2 candidate gate for the RoPE-source fix + raw BC graph capture.
set -euo pipefail
export GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC=1
exec bash /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2/GLM/run_r2_capturetorch_allgraph.sh \
  candidate /home/remichu/logs/glm-r2-allgraph-posfix-rawbc.json
