#!/usr/bin/env bash
set -euo pipefail

# EXL3 smoke quantization script for MiniMax-M3-full.
# Default target is only the RTX PRO 6000 Blackwell physical GPU 4.
#
# Usage:
#   ./quantize_minimax_m3_3bpw_rtx6000.sh          # start or auto-resume
#   ./quantize_minimax_m3_3bpw_rtx6000.sh fresh    # require empty output/work dirs
#   ./quantize_minimax_m3_3bpw_rtx6000.sh resume   # force resume
#   ./quantize_minimax_m3_3bpw_rtx6000.sh dry-run  # print command only
#
# Useful overrides:
#   BITS=3.5 ./quantize_minimax_m3_3bpw_rtx6000.sh fresh
#   CAL_ROWS=128 CAL_COLS=2048 ./quantize_minimax_m3_3bpw_rtx6000.sh fresh
#   VISIBLE_DEVICES=4 ./quantize_minimax_m3_3bpw_rtx6000.sh
#   MIN_FREE_GIB=500 ./quantize_minimax_m3_3bpw_rtx6000.sh

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/remichu/miniconda3/envs/exl_minimax/bin/python}"

IN_DIR="${IN_DIR:-/mnt/nvme2n1/gallama2/models/MiniMax-M3-full}"
OUT_DIR="${OUT_DIR:-/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-smoke}"
WORK_DIR="${WORK_DIR:-/mnt/nvme2n1/gallama2/work/MiniMax-M3-exl3-3bpw-rtx6000-smoke}"

BITS="${BITS:-3.0}"
HEAD_BITS="${HEAD_BITS:-6}"
SHARD_SIZE_MB="${SHARD_SIZE_MB:-8192}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-600}"
CAL_ROWS="${CAL_ROWS:-64}"
CAL_COLS="${CAL_COLS:-1024}"
HQ="${HQ:-1}"
PARALLEL_MODE="${PARALLEL_MODE:-0}"

# Physical GPU index. With CUDA_VISIBLE_DEVICES=4, ExLlama sees it as logical device 0.
VISIBLE_DEVICES="${VISIBLE_DEVICES:-4}"
DEVICES="${DEVICES:-0}"
DEVICE_RATIOS="${DEVICE_RATIOS:-1}"

MIN_FREE_GIB="${MIN_FREE_GIB:-450}"
MODE="${1:-auto}"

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
    echo "Move/remove them manually, or run with 'resume'/'auto'." >&2
    exit 1
  fi
fi

mkdir -p "$(dirname "$OUT_DIR")" "$WORK_DIR" "$LOG_DIR"
cd "$REPO_DIR"

exec > >(stdbuf -oL tee -a "$MAIN_LOG") 2>&1

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$VISIBLE_DEVICES"
export PYTHONUNBUFFERED=1
export MAX_JOBS="${MAX_JOBS:-4}"

CUDA_TOOLKIT="${CUDA_TOOLKIT:-/usr/local/cuda-12.8}"
export CUDA_HOME="$CUDA_TOOLKIT"
export CUDA_PATH="$CUDA_TOOLKIT"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

# Build/runtime defaults for the exl_minimax env.
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6;8.9;12.0}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/home/remichu/.cache/torch_extensions_exl_minimax_cu128}"
unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
export IN_DIR OUT_DIR WORK_DIR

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

if [[ "$MODE" == "resume" || "$MODE" == "--resume" || ( "$MODE" == "auto" && -d "$WORK_DIR" && -n "$(find "$WORK_DIR" -maxdepth 2 -type f \( -name 'job.json' -o -name 'args.json' -o -name '*.safetensors' \) -print -quit 2>/dev/null)" ) ]]; then
  CMD+=(
    --work_dir "$WORK_DIR"
    --devices "$DEVICES"
    --device_ratios "$DEVICE_RATIOS"
    --resume
  )
else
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
fi

if [[ "$HQ" != "0" && "$HQ" != "false" && "$HQ" != "no" ]]; then
  CMD+=(--hq)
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
  echo "TORCH_CUDA_ARCH_LIST: $TORCH_CUDA_ARCH_LIST"
  echo "TORCH_EXTENSIONS_DIR: $TORCH_EXTENSIONS_DIR"
  echo
  "$PYTHON" - <<'PY' || true
import os
import torch
from exllamav3.model.config import Config

print("torch", torch.__version__, "cuda", torch.version.cuda)
print("CUDA_HOME", os.environ.get("CUDA_HOME"))
print("TORCH_EXTENSIONS_DIR", os.environ.get("TORCH_EXTENSIONS_DIR"))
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

stdbuf -oL -eL "${CMD[@]}"
