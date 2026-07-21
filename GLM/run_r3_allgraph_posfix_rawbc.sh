#!/bin/bash
# Full R3 parity control with fixed RoPE staging and raw BC graph capture.
set -euo pipefail
export GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC=1
export R3_OUTPUT=/home/remichu/logs/glm-r3-allgraph-posfix-rawbc.json
export R3_EAGER_DEVS=
exec bash /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2/GLM/run_r3_graph02_pair.sh
