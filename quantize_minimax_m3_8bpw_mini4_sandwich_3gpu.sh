#!/usr/bin/env bash
set -euo pipefail

# EXL3 8bpw quantization script for the MiniMax-M3 4-layer sandwich minimodel.
# Defaults to resume mode so it can continue the interrupted/single-GPU work dir
# with three logical CUDA devices.
#
# Default target GPUs, in logical order:
#   logical 0 = physical GPU 4 = RTX PRO 6000 Blackwell, 96 GB
#   logical 1 = physical GPU 0 = RTX 5090, 32 GB
#   logical 2 = physical GPU 2 = RTX 4090, 24 GB
#
# Usage:
#   ./quantize_minimax_m3_8bpw_mini4_sandwich_3gpu.sh          # resume by default
#   ./quantize_minimax_m3_8bpw_mini4_sandwich_3gpu.sh resume   # explicit resume
#   ./quantize_minimax_m3_8bpw_mini4_sandwich_3gpu.sh fresh    # require empty output/work dirs
#   ./quantize_minimax_m3_8bpw_mini4_sandwich_3gpu.sh dry-run  # print command only
#
# Useful overrides:
#   VISIBLE_DEVICES=4,0,2 DEVICE_RATIOS=5,5,4 ./quantize_minimax_m3_8bpw_mini4_sandwich_3gpu.sh
#   SET_POWER_LIMITS=0 ./quantize_minimax_m3_8bpw_mini4_sandwich_3gpu.sh
#   POWER_LIMITS=4:450,0:450 ./quantize_minimax_m3_8bpw_mini4_sandwich_3gpu.sh

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/remichu/miniconda3/envs/exl_minimax/bin/python}"

IN_DIR="${IN_DIR:-/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich}"
OUT_DIR="${OUT_DIR:-/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich}"
WORK_DIR="${WORK_DIR:-/mnt/nvme2n1/gallama2/work/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich}"

BITS="${BITS:-8.0}"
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
MODE="${1:-resume}"

POWER_LOG_INTERVAL="${POWER_LOG_INTERVAL:-2}"
SNAPSHOT_INTERVAL="${SNAPSHOT_INTERVAL:-60}"
SYNC_INTERVAL="${SYNC_INTERVAL:-5}"
ENABLE_NVIDIA_SMI_MONITORS="${ENABLE_NVIDIA_SMI_MONITORS:-1}"
RUN_ROOT="${RUN_ROOT:-$REPO_DIR/runs/minimax_m3_quant_logs}"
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
  local path="$1"
  local parent
  if [[ -e "$path" ]]; then
    parent="$path"
  else
    parent="$(dirname "$path")"
    while [[ ! -e "$parent" && "$parent" != "/" ]]; do
      parent="$(dirname "$parent")"
    done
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
    gpu="${spec%%:*}"
    limit="${spec##*:}"
    if [[ -z "$gpu" || -z "$limit" || "$gpu" == "$limit" ]]; then
      echo "Skipping malformed POWER_LIMITS entry: $spec" >&2
      continue
    fi
    echo "Setting physical GPU $gpu power limit to ${limit}W"
    if ! nvidia-smi -i "$gpu" -pl "$limit"; then
      echo "Warning: failed to set power limit for physical GPU $gpu. Continuing." >&2
    fi
  done
}

if [[ ! -x "$PYTHON" ]]; then
  echo "Python not found/executable: $PYTHON" >&2
  echo "Expected conda env: exl_minimax" >&2
  exit 1
fi

if [[ ! -d "$IN_DIR" ]]; then
  echo "Input model directory not found: $IN_DIR" >&2
  exit 1
fi

if [[ "$MODE" == "fresh" || "$MODE" == "--fresh" ]]; then
  if has_content "$OUT_DIR" || has_content "$WORK_DIR"; then
    echo "fresh mode refuses to overwrite non-empty output/work directory." >&2
    echo "OUT_DIR:  $OUT_DIR" >&2
    echo "WORK_DIR: $WORK_DIR" >&2
    echo "Move/remove them manually, or run with 'resume'." >&2
    exit 1
  fi
fi

mkdir -p "$(dirname "$OUT_DIR")" "$WORK_DIR" "$LOG_DIR"
cd "$REPO_DIR"

exec > >(stdbuf -oL tee -a "$MAIN_LOG") 2>&1

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$VISIBLE_DEVICES"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export MAX_JOBS="${MAX_JOBS:-4}"
export IN_DIR OUT_DIR WORK_DIR

CUDA_TOOLKIT="${CUDA_TOOLKIT:-/usr/local/cuda-12.8}"
export CUDA_HOME="$CUDA_TOOLKIT"
export CUDA_PATH="$CUDA_TOOLKIT"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6;8.9;12.0}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/home/remichu/.cache/torch_extensions_exl_minimax_cu128}"
unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE

out_free_gib="$(free_gib_for_path "$OUT_DIR")"
work_free_gib="$(free_gib_for_path "$WORK_DIR")"
if (( out_free_gib < MIN_FREE_GIB )); then
  echo "Not enough free space for OUT_DIR filesystem: ${out_free_gib} GiB < ${MIN_FREE_GIB} GiB" >&2
  exit 1
fi
if (( work_free_gib < MIN_FREE_GIB )); then
  echo "Not enough free space for WORK_DIR filesystem: ${work_free_gib} GiB < ${MIN_FREE_GIB} GiB" >&2
  exit 1
fi

monitor_power() {
  echo "sample_time,index,name,pci.bus_id,power.draw.w,power.limit.w,temperature.gpu.c,utilization.gpu.percent,utilization.memory.percent,memory.used.mib,memory.total.mib,pstate,pcie.link.gen.current,pcie.link.width.current" > "$POWER_LOG"

  while true; do
    local now
    now="$(date --iso-8601=seconds)"
    nvidia-smi \
      --query-gpu=index,name,pci.bus_id,power.draw,power.limit,temperature.gpu,utilization.gpu,utilization.memory,memory.used,memory.total,pstate,pcie.link.gen.current,pcie.link.width.current \
      --format=csv,noheader,nounits \
      | awk -v now="$now" '{ print now "," $0; fflush() }'
    sync "$POWER_LOG" 2>/dev/null || sync
    sleep "$POWER_LOG_INTERVAL"
  done >> "$POWER_LOG" 2>> "$POWER_ERR_LOG"
}

monitor_nvidia_smi_snapshot() {
  while true; do
    {
      echo "===== $(date --iso-8601=seconds) ====="
      nvidia-smi || true
      nvidia-smi -q || true
      echo
    }
    sync "$SMI_SNAPSHOT_LOG" 2>/dev/null || sync
    sleep "$SNAPSHOT_INTERVAL"
  done >> "$SMI_SNAPSHOT_LOG" 2>&1
}

monitor_sync() {
  while true; do
    sync "$MAIN_LOG" "$POWER_LOG" "$SMI_SNAPSHOT_LOG" "$POWER_ERR_LOG" 2>/dev/null || sync
    sleep "$SYNC_INTERVAL"
  done
}

POWER_MONITOR_PID=""
SNAPSHOT_MONITOR_PID=""
SYNC_MONITOR_PID=""

cleanup() {
  local rc=$?
  trap - EXIT INT TERM

  if [[ -n "$POWER_MONITOR_PID" ]]; then
    kill "$POWER_MONITOR_PID" 2>/dev/null || true
    wait "$POWER_MONITOR_PID" 2>/dev/null || true
  fi

  if [[ -n "$SNAPSHOT_MONITOR_PID" ]]; then
    kill "$SNAPSHOT_MONITOR_PID" 2>/dev/null || true
    wait "$SNAPSHOT_MONITOR_PID" 2>/dev/null || true
  fi

  if [[ -n "$SYNC_MONITOR_PID" ]]; then
    kill "$SYNC_MONITOR_PID" 2>/dev/null || true
    wait "$SYNC_MONITOR_PID" 2>/dev/null || true
  fi

  echo
  echo "Finished at: $(date --iso-8601=seconds)"
  echo "Exit code: $rc"
  echo "Logs: $LOG_DIR"
  sync "$LOG_DIR" 2>/dev/null || sync
  exit "$rc"
}
trap cleanup EXIT INT TERM

CMD=(
  "$PYTHON" "convert.py"
)

if [[ "$MODE" == "resume" || "$MODE" == "--resume" ]]; then
  CMD+=(
    --work_dir "$WORK_DIR"
    --devices "$DEVICES"
    --device_ratios "$DEVICE_RATIOS"
    --resume
  )
elif [[ "$MODE" == "fresh" || "$MODE" == "--fresh" ]]; then
  CMD+=(
    --in_dir "$IN_DIR"
    --out_dir "$OUT_DIR"
    --work_dir "$WORK_DIR"
    --bits "$BITS"
    --head_bits "$HEAD_BITS"
    --cal_rows "$CAL_ROWS"
    --cal_cols "$CAL_COLS"
    --shard_size "$SHARD_SIZE_MB"
    --checkpoint_interval "$CHECKPOINT_INTERVAL"
    --devices "$DEVICES"
    --device_ratios "$DEVICE_RATIOS"
  )
elif [[ "$MODE" == "dry-run" || "$MODE" == "--dry-run" ]]; then
  # Prefer showing the resume command, since this script defaults to resuming the existing job.
  CMD+=(
    --work_dir "$WORK_DIR"
    --devices "$DEVICES"
    --device_ratios "$DEVICE_RATIOS"
    --resume
  )
else
  echo "Unsupported mode: $MODE" >&2
  echo "Use one of: resume, fresh, dry-run" >&2
  exit 1
fi

if [[ "$MODE" == "fresh" || "$MODE" == "--fresh" ]]; then
  if [[ "$HQ" != "0" && "$HQ" != "false" && "$HQ" != "no" ]]; then
    CMD+=(--hq)
  fi
fi

if [[ "$PARALLEL_MODE" != "0" && "$PARALLEL_MODE" != "false" && "$PARALLEL_MODE" != "no" ]]; then
  CMD+=(--parallel_mode)
fi

{
  echo "===== run metadata ====="
  date --iso-8601=seconds
  hostname
  echo
  nvidia-smi -L || true
  echo
  nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,power.limit --format=csv || true
  echo
  echo "Python: $PYTHON"
  echo "CUDA_TOOLKIT: $CUDA_TOOLKIT"
  echo "CUDA_HOME: $CUDA_HOME"
  echo "PYTORCH_CUDA_ALLOC_CONF: $PYTORCH_CUDA_ALLOC_CONF"
  echo "TORCH_CUDA_ARCH_LIST: $TORCH_CUDA_ARCH_LIST"
  echo "TORCH_EXTENSIONS_DIR: $TORCH_EXTENSIONS_DIR"
  echo "POWER_LIMITS: $POWER_LIMITS"
  echo
  "$PYTHON" - <<'PY' || true
import os
import torch
from exllamav3.model.config import Config

print("torch", torch.__version__, "cuda", torch.version.cuda)
print("CUDA_HOME", os.environ.get("CUDA_HOME"))
print("PYTORCH_CUDA_ALLOC_CONF", os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))
print("TORCH_EXTENSIONS_DIR", os.environ.get("TORCH_EXTENSIONS_DIR"))
print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("cuda devices", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))

cfg = Config.from_directory(os.environ["IN_DIR"])
print("config", type(cfg).__name__, cfg.architecture, cfg.tensor_prefix, cfg.hidden_size, cfg.num_hidden_layers)
PY
} > "$LOG_DIR/metadata.txt" 2>&1

cp "$0" "$LOG_DIR/script_snapshot.sh" 2>/dev/null || true

if [[ "$ENABLE_NVIDIA_SMI_MONITORS" == "0" || "$ENABLE_NVIDIA_SMI_MONITORS" == "false" || "$ENABLE_NVIDIA_SMI_MONITORS" == "no" ]]; then
  echo "nvidia-smi background monitors disabled by ENABLE_NVIDIA_SMI_MONITORS=$ENABLE_NVIDIA_SMI_MONITORS"
else
  monitor_power &
  POWER_MONITOR_PID=$!
  monitor_nvidia_smi_snapshot &
  SNAPSHOT_MONITOR_PID=$!
fi

monitor_sync &
SYNC_MONITOR_PID=$!

sleep 1

echo "Repo:      $REPO_DIR"
echo "Python:    $PYTHON"
echo "Input:     $IN_DIR"
echo "Output:    $OUT_DIR"
echo "Work:      $WORK_DIR"
echo "Log dir:   $LOG_DIR"
echo "Main log:  $MAIN_LOG"
if [[ -n "$POWER_MONITOR_PID" || -n "$SNAPSHOT_MONITOR_PID" ]]; then
  echo "Power log: $POWER_LOG"
  echo "Snapshot:  $SMI_SNAPSHOT_LOG"
else
  echo "Power log: disabled"
  echo "Snapshot:  disabled"
fi
echo "Free OUT filesystem:  ${out_free_gib} GiB"
echo "Free WORK filesystem: ${work_free_gib} GiB"
echo "Visible physical GPUs: $CUDA_VISIBLE_DEVICES"
echo "Logical quant devices: $DEVICES"
echo "Device ratios: $DEVICE_RATIOS"
echo "Power limits: $POWER_LIMITS"
echo "Bits: $BITS"
echo "Head bits: $HEAD_BITS"
echo "Calibration: rows=$CAL_ROWS cols=$CAL_COLS"
echo "HQ: $HQ"
echo "Parallel mode: $PARALLEL_MODE"
echo
printf 'Command:'
printf ' %q' "${CMD[@]}"
echo

if [[ "$MODE" == "dry-run" || "$MODE" == "--dry-run" ]]; then
  exit 0
fi

apply_power_limits

stdbuf -oL -eL "${CMD[@]}"
