#!/bin/bash
# Full 256-token all-segment R3 gate after the RoPE position-source fix.
set -euo pipefail
export R3_EAGER_DEVS=
export R3_OUTPUT=/home/remichu/logs/glm-r3-allgraph-posfix.json
exec bash /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2/GLM/run_r3_graph02_pair.sh
