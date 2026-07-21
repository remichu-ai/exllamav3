#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
PYTHON=/home/remichu/miniconda3/envs/exl_glm/bin/python
BASE=/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1
OUT=/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8
OVERRIDE="$ROOT/GLM/glm5_2_hybrid_3p0_hq8_attn_shared_dense.yaml"
LOG_DIR=/home/remichu/logs/glm-3p1-hq8-materialize
MIN_FREE_GIB=${MIN_FREE_GIB:-300}

if [[ -e "$OUT" && -n "$(find "$OUT" -mindepth 1 -print -quit 2>/dev/null)" ]]; then
  echo "Refusing to overwrite non-empty output: $OUT" >&2
  exit 1
fi

free_gib=$(df -Pk "$(dirname "$OUT")" | awk 'NR == 2 { printf "%d", $4 / 1024 / 1024 }')
if (( free_gib < MIN_FREE_GIB )); then
  echo "Insufficient safe free space: ${free_gib} GiB < ${MIN_FREE_GIB} GiB" >&2
  echo "Expected output is about 277.1 GiB; keep at least 20 GiB headroom." >&2
  exit 1
fi

mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/materialize.log") 2>&1

echo "[$(date --iso-8601=seconds)] Materializing GLM-5.2 3.1bpw HQ8 MUL1"
echo "Base: $BASE"
echo "Override: $OVERRIDE"
echo "Output: $OUT"
echo "Free before compile: ${free_gib} GiB"

CUDA_VISIBLE_DEVICES='' \
PYTHONPATH="$ROOT" \
"$PYTHON" -u "$ROOT/util/recompile.py" \
  -i "$BASE" \
  -o "$OUT" \
  -or "$OVERRIDE" \
  -ss 8192

echo "[$(date --iso-8601=seconds)] Materialization complete"
du -sh "$OUT"
