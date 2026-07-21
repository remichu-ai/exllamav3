#!/usr/bin/env bash
set -euo pipefail

export GLM_DECODE_SEGMENT_GRAPH=0
exec bash /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2/GLM/run_3bpw_64k_baseline.sh
