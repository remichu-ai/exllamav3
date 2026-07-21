#!/bin/bash
# Repeat the cuda:0+2 pair while capturing raw BC kernels in both graphs.
set -euo pipefail
export GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC=1
export R3_OUTPUT=/home/remichu/logs/glm-r3-graph02-pair-rawbc.json
exec bash /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2/GLM/run_r3_graph02_pair.sh
