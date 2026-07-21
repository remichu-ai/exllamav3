#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# EXL3 3.0bpw quantization script for the GLM-5.2 4-layer minimodel.
#
# Minimodel = layers 0,1,2,3 from the full 78-layer model + embed_tokens + norm
# + lm_head. Covers MLA attention (layers 0-3), dense MLP (0-2), and MoE (layer
# 3). Built by the Phase-1 extraction step (see GLM/phase_1_minimodel_quant.md).
#
# Modeled on quantize_minimax_m3_3bpw_mini4_3gpu.sh. The EXL3 pipeline is
# model-agnostic once the architecture (glm_moe_dsa) is registered.
#
#  !!! PREREQUISITES (not yet met) !!!
#   - exllamav3/architecture/glm5_moe_dsa.py must exist and be registered in
#     architecture/architectures.py (Phase 1, Steps 1-3).
#   - The 4-layer minimodel must already be extracted to $IN_DIR (Phase 1,
#     Step 4).
#  This script will FAIL at Config load until those exist.
#
# Default target GPUs, in logical order:
#   logical 0 = physical GPU 4 = RTX PRO 6000 Blackwell, 96 GB
#   logical 1 = physical GPU 0 = RTX 5090, 32 GB
#   logical 2 = physical GPU 2 = RTX 4090, 24 GB
#
# Usage:
#   ./quantize_glm5_2_minimodel_3bpw.sh fresh     # first run (empty out/work)
#   ./quantize_glm5_2_minimodel_3bpw.sh resume    # continue interrupted
#   ./quantize_glm5_2_minimodel_3bpw.sh dry-run   # print command only
#
# Useful overrides:
#   BITS=4.0 ./quantize_glm5_2_minimodel_3bpw.sh fresh
#   VISIBLE_DEVICES=4,0,2 DEVICE_RATIOS=5,5,4 ./quantize_glm5_2_minimodel_3bpw.sh
#   SET_POWER_LIMITS=0 ./quantize_glm5_2_minimodel_3bpw.sh
# =============================================================================

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/home/remichu/miniconda3/envs/exl_minimax/bin/python}"

# 4-layer minimodel: layers 0,1,2,3 from the full model
IN_DIR="${IN_DIR:-/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer}"
OUT_DIR="${OUT_DIR:-/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3bpw-mini-4layer}"
WORK_DIR="${WORK_DIR:-/mnt/nvme2n1/gallama2/work/GLM-5.2-exl3-3bpw-mini-4layer}"

BITS="${BITS:-3.0}"
HEAD_BITS="${HEAD_BITS:-8}"
SHARD_SIZE_MB="${SHARD_SIZE_MB:-8192}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-600}"
CAL_ROWS="${CAL_ROWS:-250}"
CAL_COLS="${CAL_COLS:-2048}"
HQ="${HQ:-1}"
PARALLEL_MODE="${PARALLEL_MODE:-1}"

# Physical GPU order controls logical CUDA order. Keep RTX PRO 6000 first.
VISIBLE_DEVICES="${VISIBLE_DEVICES:-4,0,2}"
DEVICES="${DEVICES:-0,1,2}"
DEVICE_RATIOS="${DEVICE_RATIOS:-5,5,4}"

SET_POWER_LIMITS="${SET_POWER_LIMITS:-1}"
POWER_LIMITS="${POWER_LIMITS:-4:450,0:450}"

MIN_FREE_GIB="${MIN_FREE_GIB:-50}"
MODE="${MODE:-${1:-fresh}}"

POWER_LOG_INTERVAL="${POWER_LOG_INTERVAL:-2}"
SNAPSHOT_INTERVAL="${SNAPSHOT_INTERVAL:-60}"
SYNC_INTERVAL="${SYNC_INTERVAL:-5}"
ENABLE_NVIDIA_SMI_MONITORS="${ENABLE_NVIDIA_SMI_MONITORS:-1}"
RUN_ROOT="${RUN_ROOT:-$REPO_DIR/runs/glm_quant_logs}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-$RUN_ROOT/$RUN_ID}"
MAIN_LOG="$LOG_DIR/quantize.log"
POWER_LOG="$LOG_DIR/gpu_power.csv"
POWER_ERR_LOG="$LOG_DIR/gpu_power_errors.log"
SMI_SNAPSHOT_LOG="$LOG_DIR/nvidia_smi_snapshots.log"

has_content() {
  [[ -e "$1" ]] && [[ -n "$(find "$1" -mindepth 1 -print -quit 2>/dev/null)" ]]
}

free_gib_for_path() {
  local path="$1" parent
  if [[ -e "$path" ]]; then parent="$path"; else
    parent="$(dirname "$path")"
    while [[ ! -e "$parent" && "$parent" != "/" ]]; do parent="$(dirname "$parent")"; done
  fi
  df -Pk "$parent" | awk 'NR == 2 { printf "%.0f", $4 / 1024 / 1024 }'
}

apply_power_limits() {
  if [[ "$SET_POWER_LIMITS" == "0" || "$SET_POWER_LIMITS" == "false" || "$SET_POWER_LIMITS" == "no" ]]; then
    echo "Power-limit changes disabled by SET_POWER_LIMITS=$SET_POWER_LIMITS"
    return
  fi
  local spec gpu limit
  IFS=',' read -ra specs <<< "$POWER_LIMITS"
  for spec in "${specs[@]}"; do
    gpu="${spec%%:*}"; limit="${spec##*:}"
    if [[ -z "$gpu" || -z "$limit" || "$gpu" == "$limit" ]]; then
      echo "Skipping malformed POWER_LIMITS entry: $spec" >&2; continue
    fi
    echo "Setting physical GPU $gpu power limit to ${limit}W"
    nvidia-smi -i "$gpu" -pl "$limit" || echo "Warning: failed to set power limit for GPU $gpu. Continuing." >&2
  done
}

if [[ ! -x "$PYTHON" ]]; then echo "Python not found/executable: $PYTHON" >&2; exit 1; fi
if [[ ! -d "$IN_DIR" ]]; then
  echo "Input minimodel directory not found: $IN_DIR" >&2
  echo "Build the 4-layer minimodel first (Phase 1, Step 4)." >&2
  exit 1
fi

if [[ "$MODE" == "fresh" || "$MODE" == "--fresh" ]]; then
  if has_content "$OUT_DIR" || has_content "$WORK_DIR"; then
    echo "fresh mode refuses to overwrite non-empty output/work directory." >&2
    echo "OUT_DIR:  $OUT_DIR" >&2; echo "WORK_DIR: $WORK_DIR" >&2
    echo "Move/remove them manually, or run with 'resume'/'dry-run'." >&2; exit 1
  fi
fi

mkdir -p "$(dirname "$OUT_DIR")" "$WORK_DIR" "$LOG_DIR"
cd "$REPO_DIR"

exec > >(stdbuf -oL tee -a "$MAIN_LOG") 2>&1

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$VISIBLE_DEVICES"
export PYTHONUNBUFFERED=1
export MAX_JOBS="${MAX_JOBS:-4}"
export IN_DIR OUT_DIR WORK_DIR
# Required allocator setting for reliable CUDA usage (see repo AGENTS.md).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

CUDA_TOOLKIT="${CUDA_TOOLKIT:-/usr/local/cuda-12.8}"
export CUDA_HOME="$CUDA_TOOLKIT" CUDA_PATH="$CUDA_TOOLKIT"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6;8.9;12.0}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/home/remichu/.cache/torch_extensions_exl_minimax_cu128}"
unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE

out_free_gib="$(free_gib_for_path "$OUT_DIR")"
work_free_gib="$(free_gib_for_path "$WORK_DIR")"
if (( out_free_gib < MIN_FREE_GIB )); then echo "Not enough free space for OUT_DIR: ${out_free_gib} GiB < ${MIN_FREE_GIB} GiB" >&2; exit 1; fi
if (( work_free_gib < MIN_FREE_GIB )); then echo "Not enough free space for WORK_DIR: ${work_free_gib} GiB < ${MIN_FREE_GIB} GiB" >&2; exit 1; fi

monitor_power() {
  echo "sample_time,index,name,pci.bus.id,power.draw.w,power.limit.w,temperature.gpu.c,utilization.gpu.percent,memory.used.mib,memory.total.mib" > "$POWER_LOG"
  while true; do
    local now; now="$(date --iso-8601=seconds)"
    nvidia-smi --query-gpu=index,name,pci.bus.id,power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used,memory.total \
      --format=csv,noheader,nounits | awk -v now="$now" '{ print now "," $0; fflush() }'
    sync "$POWER_LOG" 2>/dev/null || sync; sleep "$POWER_LOG_INTERVAL"
  done >> "$POWER_LOG" 2>> "$POWER_ERR_LOG"
}
monitor_snapshot() {
  while true; do { echo "===== $(date --iso-8601=seconds) ====="; nvidia-smi || true; echo; } >> "$SMI_SNAPSHOT_LOG" 2>&1
    sync "$SMI_SNAPSHOT_LOG" 2>/dev/null || sync; sleep "$SNAPSHOT_INTERVAL"; done
}
monitor_sync() { while true; do sync "$MAIN_LOG" "$POWER_LOG" "$SMI_SNAPSHOT_LOG" 2>/dev/null || sync; sleep "$SYNC_INTERVAL"; done }

POWER_MONITOR_PID=""; SNAP_MONITOR_PID=""; SYNC_MONITOR_PID=""
cleanup() {
  local rc=$?; trap - EXIT INT TERM
  for pid in "$POWER_MONITOR_PID" "$SNAP_MONITOR_PID" "$SYNC_MONITOR_PID"; do
    [[ -n "$pid" ]] && { kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; }
  done
  echo; echo "Finished at: $(date --iso-8601=seconds)"; echo "Exit code: $rc"; echo "Logs: $LOG_DIR"
  sync "$LOG_DIR" 2>/dev/null || sync; exit "$rc"
}
trap cleanup EXIT INT TERM

CMD=("$PYTHON" "convert.py")
if [[ "$MODE" == "resume" || "$MODE" == "--resume" ]]; then
  CMD+=(--work_dir "$WORK_DIR" --devices "$DEVICES" --device_ratios "$DEVICE_RATIOS" --resume)
elif [[ "$MODE" == "fresh" || "$MODE" == "--fresh" ]]; then
  CMD+=(--in_dir "$IN_DIR" --out_dir "$OUT_DIR" --work_dir "$WORK_DIR" \
        --bits "$BITS" --head_bits "$HEAD_BITS" --cal_rows "$CAL_ROWS" --cal_cols "$CAL_COLS" \
        --shard_size "$SHARD_SIZE_MB" --checkpoint_interval "$CHECKPOINT_INTERVAL" \
        --devices "$DEVICES" --device_ratios "$DEVICE_RATIOS")
elif [[ "$MODE" == "dry-run" || "$MODE" == "--dry-run" ]]; then
  CMD+=(--work_dir "$WORK_DIR" --devices "$DEVICES" --device_ratios "$DEVICE_RATIOS" --resume)
else
  echo "Unsupported mode: $MODE. Use one of: fresh, resume, dry-run" >&2; exit 1
fi

if [[ "$MODE" == "fresh" || "$MODE" == "--fresh" ]]; then
  [[ "$HQ" != "0" && "$HQ" != "false" && "$HQ" != "no" ]] && CMD+=(--hq)
fi
[[ "$PARALLEL_MODE" != "0" && "$PARALLEL_MODE" != "false" && "$PARALLEL_MODE" != "no" ]] && CMD+=(--parallel_mode)

{
  echo "===== run metadata ====="; date --iso-8601=seconds; hostname; echo
  nvidia-smi -L || true; echo
  nvidia-smi --query-gpu=index,name,pci.bus.id,memory.total,power.limit --format=csv || true; echo
  echo "Python: $PYTHON"; echo "CUDA_HOME: $CUDA_HOME"; echo "TORCH_CUDA_ARCH_LIST: $TORCH_CUDA_ARCH_LIST"
  echo "PYTORCH_CUDA_ALLOC_CONF: $PYTORCH_CUDA_ALLOC_CONF"; echo "POWER_LIMITS: $POWER_LIMITS"; echo
  "$PYTHON" - <<'PY' || true
import os, torch
from exllamav3.model.config import Config
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
try:
    cfg = Config.from_directory(os.environ["IN_DIR"])
    print("config", type(cfg).__name__, cfg.architecture, cfg.hidden_size, cfg.num_hidden_layers)
except Exception as e:
    print("CONFIG LOAD FAILED (expected if glm_moe_dsa arch not registered yet):", repr(e))
PY
} > "$LOG_DIR/metadata.txt" 2>&1

cp "$0" "$LOG_DIR/script_snapshot.sh" 2>/dev/null || true

if [[ "$ENABLE_NVIDIA_SMI_MONITORS" != "0" && "$ENABLE_NVIDIA_SMI_MONITORS" != "false" && "$ENABLE_NVIDIA_SMI_MONITORS" != "no" ]]; then
  monitor_power & POWER_MONITOR_PID=$!
  monitor_snapshot & SNAP_MONITOR_PID=$!
fi
monitor_sync & SYNC_MONITOR_PID=$!
sleep 1

echo "Repo:      $REPO_DIR"
echo "Input:     $IN_DIR"
echo "Output:    $OUT_DIR"
echo "Work:      $WORK_DIR"
echo "Log dir:   $LOG_DIR"
echo "Free OUT filesystem:  ${out_free_gib} GiB"
echo "Free WORK filesystem: ${work_free_gib} GiB"
echo "Visible physical GPUs: $CUDA_VISIBLE_DEVICES"
echo "Logical quant devices: $DEVICES"
echo "Device ratios: $DEVICE_RATIOS"
echo "Bits: $BITS  Head bits: $HEAD_BITS"
echo "Calibration: rows=$CAL_ROWS cols=$CAL_COLS  HQ: $HQ  Parallel: $PARALLEL_MODE"
echo
printf 'Command:'; printf ' %q' "${CMD[@]}"; echo

if [[ "$MODE" == "dry-run" || "$MODE" == "--dry-run" ]]; then exit 0; fi

apply_power_limits
stdbuf -oL -eL "${CMD[@]}"
