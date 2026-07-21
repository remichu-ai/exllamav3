#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# EXL3 quantization of the FULL GLM-5.2 model (GlmMoeDsaForCausalLM, 753B),
# targeting 2.0 bpw with the MUL1 codebook.
#
# PURPOSE
# This is the low-bitrate source for a MUL1-only ExLlamaV3 optimizer mix:
#
#   2.0bpw MUL1 (this model) -> 3.0bpw MUL1 -> 4.0bpw MUL1 HQ8
#
# It is not intended to replace the production 3.0bpw model directly. The
# optimizer can retain low-impact routed-expert groups from this source and
# spend the recovered budget on 3/4-bit routed experts or the HQ8 source's
# sensitive attention/shared/dense groups.
#
# Quantization settings are deliberately compatible with the existing sources:
#   - body:       2.0 bpw, normal HQ allocation (no forced class override)
#   - lm_head:    8 bpw
#   - DSA indexer: 6 bpw
#   - MTP block:  4 bpw (matches the existing 3.0 MUL1 and 4.0/HQ8 artifacts)
#   - codebook:   MUL1 only
#
# Group overrides are disabled by default so this model remains the low anchor.
# A dedicated wrapper may opt in with ALLOW_GROUP_OVERRIDE=1 and
# FORCE_BPW_GROUPS="<bpw>:<classes>[;<bpw>:<classes>]".
#
# IMPORTANT: --parallel_mode corrupted layer-0 MUL1 scale metadata in earlier
# runs and caused NaN Hessians/Cholesky failures. It remains fail-closed.
#
# Environment: exl_glm (CUDA 13.2 / torch 2.12). The editable ExLlamaV3 install
# must point at this worktree. Do not override TORCH_EXTENSIONS_DIR.
#
# -----------------------------------------------------------------------------
# DISK
# OUT_DIR and WORK_DIR are deliberately both on nvme2n1. Expected sizes are
# approximately 180-200 GiB for the compiled model plus 200-225 GiB for work,
# checkpoints, and qtensors. The compile-time coexistence peak should remain
# below about 430 GiB; MIN_FREE_GIB defaults to 430 for a guarded fresh run.
#
# The BF16 source remains on / and is read-only.
#
# -----------------------------------------------------------------------------
# GPUs
# Default quant GPUs are the three Blackwell cards:
#   physical 0 = RTX PRO 6000 96 GB -> logical 0
#   physical 6 = RTX PRO 6000 96 GB -> logical 1
#   physical 7 = RTX 5090     32 GB -> logical 2
#
# All three must be free. The script checks active compute processes and aborts
# rather than disrupting a server. Override VISIBLE_DEVICES/DEVICES/RATIOS to
# use a different free Blackwell set.
#
# -----------------------------------------------------------------------------
# ALWAYS launch the real conversion in tmux. Example:
#
#   mkdir -p /home/remichu/logs
#   tmux new-session -d -s glm52-2bpw-mul1 \
#     'cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
#      ./GLM/quantize_glm5_2_full_2.0bpw_mul1.sh auto \
#      2>&1 | tee -a /home/remichu/logs/glm52-2bpw-mul1-launch.log'
#
# Monitor without attaching:
#   tmux capture-pane -pt glm52-2bpw-mul1 -S -80
#   tail -n 100 /home/remichu/logs/glm52-2bpw-mul1-launch.log
#
# Modes:
#   ./GLM/quantize_glm5_2_full_2.0bpw_mul1.sh fresh
#   ./GLM/quantize_glm5_2_full_2.0bpw_mul1.sh resume
#   ./GLM/quantize_glm5_2_full_2.0bpw_mul1.sh auto
#   ./GLM/quantize_glm5_2_full_2.0bpw_mul1.sh dry-run
#
# Useful overrides:
#   SET_POWER_LIMITS=0 ./GLM/quantize_glm5_2_full_2.0bpw_mul1.sh auto
#   VISIBLE_DEVICES=7 DEVICES=0 DEVICE_RATIOS=1 ./GLM/... auto
#   SKIP_SPACE_CHECK=1 ./GLM/quantize_glm5_2_full_2.0bpw_mul1.sh auto
# =============================================================================

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/home/remichu/miniconda3/envs/exl_glm/bin/python}"

IN_DIR="${IN_DIR:-/home/remichu/gallama/models/GLM-5.2-Full}"
OUT_DIR="${OUT_DIR:-/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-2.0bpw-idx${INDEXER_BITS:-6}.0-mul1}"
WORK_DIR="${WORK_DIR:-/mnt/nvme2n1/gallama2/work/GLM-5.2-exl3-2.0bpw-idx-mul1-work}"

CODEBOOK="${CODEBOOK:-mul1}"
BITS="${BITS:-2.0}"
HEAD_BITS="${HEAD_BITS:-8}"
INDEXER_BITS="${INDEXER_BITS:-6}"
MTP_BITS="${MTP_BITS:-4}"
SHARD_SIZE_MB="${SHARD_SIZE_MB:-8192}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-600}"
CAL_ROWS="${CAL_ROWS:-250}"
CAL_COLS="${CAL_COLS:-2048}"
HQ="${HQ:-1}"
PARALLEL_MODE="${PARALLEL_MODE:-0}"
FORCE_BPW_GROUPS="${FORCE_BPW_GROUPS:-}"
ALLOW_GROUP_OVERRIDE="${ALLOW_GROUP_OVERRIDE:-0}"

VISIBLE_DEVICES="${VISIBLE_DEVICES:-0,6,7}"
DEVICES="${DEVICES:-0,1,2}"
DEVICE_RATIOS="${DEVICE_RATIOS:-1,1,1}"

SET_POWER_LIMITS="${SET_POWER_LIMITS:-1}"
POWER_LIMITS="${POWER_LIMITS:-0:430,6:430,7:430}"
ALLOW_BUSY_GPU="${ALLOW_BUSY_GPU:-0}"
ALLOW_NO_TMUX="${ALLOW_NO_TMUX:-0}"

MIN_FREE_GIB="${MIN_FREE_GIB:-430}"
SKIP_SPACE_CHECK="${SKIP_SPACE_CHECK:-0}"
MODE="${MODE:-${1:-auto}}"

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

is_true() {
  [[ "$1" != "0" && "$1" != "false" && "$1" != "no" ]]
}

has_content() {
  [[ -e "$1" ]] && [[ -n "$(find "$1" -mindepth 1 -print -quit 2>/dev/null)" ]]
}

existing_parent() {
  local path="$1" parent
  if [[ -e "$path" ]]; then
    parent="$path"
  else
    parent="$(dirname "$path")"
    while [[ ! -e "$parent" && "$parent" != "/" ]]; do
      parent="$(dirname "$parent")"
    done
  fi
  printf '%s' "$parent"
}

free_gib_for_path() {
  df -Pk "$(existing_parent "$1")" | awk 'NR == 2 { printf "%.0f", $4 / 1024 / 1024 }'
}

fs_device_for_path() {
  df -Pk "$(existing_parent "$1")" | awk 'NR == 2 { print $1 }'
}

used_gib_for_path() {
  [[ -e "$1" ]] || { echo 0; return; }
  du -sk "$1" | awk '{ printf "%.0f", $1 / 1024 / 1024 }'
}

check_quant_gpus_free() {
  is_true "$ALLOW_BUSY_GPU" && return
  local gpu pids busy=0
  IFS=',' read -ra gpu_list <<< "$VISIBLE_DEVICES"
  for gpu in "${gpu_list[@]}"; do
    pids="$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
    if [[ -n "$pids" ]]; then
      echo "Physical GPU $gpu has active compute PID(s): ${pids//$'\n'/, }" >&2
      busy=1
    fi
  done
  if (( busy )); then
    echo "Stop the model/server using the quant GPUs, then rerun." >&2
    echo "Set ALLOW_BUSY_GPU=1 only if sharing those GPUs is intentional." >&2
    exit 1
  fi
}

apply_power_limits() {
  if ! is_true "$SET_POWER_LIMITS"; then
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
    nvidia-smi -i "$gpu" -pl "$limit" || \
      echo "Warning: failed to set power limit for GPU $gpu. Continuing." >&2
  done
}

if [[ "$CODEBOOK" != "mul1" ]]; then
  echo "Refusing CODEBOOK=$CODEBOOK: this optimizer source must be MUL1." >&2
  exit 1
fi
if [[ "$BITS" != "2.0" ]]; then
  echo "Refusing BITS=$BITS: this launcher is pinned to the 2.0bpw low anchor." >&2
  exit 1
fi
if [[ -n "$FORCE_BPW_GROUPS" ]] && ! is_true "$ALLOW_GROUP_OVERRIDE"; then
  echo "Refusing FORCE_BPW_GROUPS without ALLOW_GROUP_OVERRIDE=1." >&2
  echo "Use a dedicated selective-bitrate wrapper instead of changing the low anchor." >&2
  exit 1
fi
if is_true "$PARALLEL_MODE"; then
  echo "Refusing unqualified MUL1 parallel mode." >&2
  exit 1
fi
if [[ ! -x "$PYTHON" ]]; then
  echo "Python not found/executable: $PYTHON" >&2
  exit 1
fi
if [[ ! -d "$IN_DIR" ]]; then
  echo "Input model directory not found: $IN_DIR" >&2
  exit 1
fi

if [[ "$MODE" == "auto" || "$MODE" == "--auto" ]]; then
  if has_content "$WORK_DIR" && \
     [[ -n "$(find "$WORK_DIR" -maxdepth 2 -type f \( -name 'job.json' -o -name 'args.json' -o -name '*.safetensors' \) -print -quit 2>/dev/null)" ]]; then
    MODE="resume"
  else
    MODE="fresh"
  fi
  echo "auto -> $MODE"
fi

case "$MODE" in
  fresh|--fresh|resume|--resume|dry-run|--dry-run) ;;
  *) echo "Unsupported mode: $MODE. Use fresh, resume, auto, or dry-run." >&2; exit 1 ;;
esac

if [[ "$MODE" != "dry-run" && "$MODE" != "--dry-run" ]] && \
   [[ -z "${TMUX:-}" ]] && ! is_true "$ALLOW_NO_TMUX"; then
  echo "Refusing to start a long quantization outside tmux." >&2
  echo "Use the tmux command documented at the top of this script." >&2
  exit 1
fi

if [[ "$MODE" == "fresh" || "$MODE" == "--fresh" ]]; then
  if has_content "$OUT_DIR" || has_content "$WORK_DIR"; then
    echo "fresh mode refuses to overwrite non-empty output/work directories." >&2
    echo "OUT_DIR:  $OUT_DIR" >&2
    echo "WORK_DIR: $WORK_DIR" >&2
    echo "Move/remove them manually, or run resume/auto." >&2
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
export IN_DIR OUT_DIR WORK_DIR

# A parent shell may retain an override. Only an explicit wrapper opt-in may
# pass one through; otherwise it must not leak into the 2.0bpw low anchor.
if [[ -n "$FORCE_BPW_GROUPS" ]]; then
  export GLM_FORCE_BPW_GROUPS="$FORCE_BPW_GROUPS"
elif [[ -n "${GLM_FORCE_BPW_GROUPS:-}" ]]; then
  echo "Unsetting inherited GLM_FORCE_BPW_GROUPS=$GLM_FORCE_BPW_GROUPS"
  unset GLM_FORCE_BPW_GROUPS
else
  unset GLM_FORCE_BPW_GROUPS || true
fi

export GLM_MLA_ABSORBED=0
export GLM_DSA_SPARSE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

CUDA_TOOLKIT="${CUDA_TOOLKIT:-/usr/local/cuda-13.2}"
export CUDA_HOME="$CUDA_TOOLKIT" CUDA_PATH="$CUDA_TOOLKIT"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
PYTHON_BIN_DIR="$(dirname "$PYTHON")"
export PATH="$PYTHON_BIN_DIR:$PATH"

if [[ -f ~/.cache/torch_extensions/py312_cu132/exllamav3_ext/lock ]]; then
  echo "Stale JIT extension lock detected, clearing cache for a clean rebuild." >&2
  rm -rf ~/.cache/torch_extensions/py312_cu132/exllamav3_ext 2>/dev/null || true
fi

out_free_gib="$(free_gib_for_path "$OUT_DIR")"
work_free_gib="$(free_gib_for_path "$WORK_DIR")"
out_existing_gib="$(used_gib_for_path "$OUT_DIR")"
work_existing_gib="$(used_gib_for_path "$WORK_DIR")"
out_device="$(fs_device_for_path "$OUT_DIR")"
work_device="$(fs_device_for_path "$WORK_DIR")"

if [[ "$out_device" == "$work_device" ]]; then
  reusable_gib=$((out_free_gib + out_existing_gib + work_existing_gib))
  space_summary="shared filesystem reusable ${reusable_gib} GiB"
  if ! is_true "$SKIP_SPACE_CHECK" && (( reusable_gib < MIN_FREE_GIB )); then
    echo "Not enough free/reusable space on the shared OUT/WORK filesystem:" >&2
    echo "${reusable_gib} GiB < ${MIN_FREE_GIB} GiB required." >&2
    exit 1
  fi
else
  out_reusable_gib=$((out_free_gib + out_existing_gib))
  work_reusable_gib=$((work_free_gib + work_existing_gib))
  space_summary="OUT reusable ${out_reusable_gib} GiB; WORK reusable ${work_reusable_gib} GiB"
  if ! is_true "$SKIP_SPACE_CHECK" && \
     (( out_reusable_gib < MIN_FREE_GIB || work_reusable_gib < MIN_FREE_GIB )); then
    echo "OUT and WORK are on separate filesystems; each needs ${MIN_FREE_GIB} GiB reusable." >&2
    echo "$space_summary" >&2
    exit 1
  fi
fi

monitor_power() {
  echo "sample_time,index,name,pci.bus.id,power.draw.w,power.limit.w,temperature.gpu.c,utilization.gpu.percent,memory.used.mib,memory.total.mib" > "$POWER_LOG"
  while true; do
    local now
    now="$(date --iso-8601=seconds)"
    nvidia-smi --query-gpu=index,name,pci.bus_id,power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used,memory.total \
      --format=csv,noheader,nounits | awk -v now="$now" '{ print now "," $0; fflush() }'
    sync "$POWER_LOG" 2>/dev/null || sync
    sleep "$POWER_LOG_INTERVAL"
  done >> "$POWER_LOG" 2>> "$POWER_ERR_LOG"
}

monitor_snapshot() {
  while true; do
    { echo "===== $(date --iso-8601=seconds) ====="; nvidia-smi || true; echo; } >> "$SMI_SNAPSHOT_LOG" 2>&1
    sync "$SMI_SNAPSHOT_LOG" 2>/dev/null || sync
    sleep "$SNAPSHOT_INTERVAL"
  done
}

monitor_sync() {
  while true; do
    sync "$MAIN_LOG" "$POWER_LOG" "$SMI_SNAPSHOT_LOG" 2>/dev/null || sync
    sleep "$SYNC_INTERVAL"
  done
}

POWER_MONITOR_PID=""
SNAP_MONITOR_PID=""
SYNC_MONITOR_PID=""
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  for pid in "$POWER_MONITOR_PID" "$SNAP_MONITOR_PID" "$SYNC_MONITOR_PID"; do
    if [[ -n "$pid" ]]; then
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
  echo
  echo "Finished at: $(date --iso-8601=seconds)"
  echo "Exit code: $rc"
  echo "Logs: $LOG_DIR"
  sync "$LOG_DIR" 2>/dev/null || sync
  exit "$rc"
}
trap cleanup EXIT INT TERM

CMD=("$PYTHON" "convert.py")
if [[ "$MODE" == "resume" || "$MODE" == "--resume" ]]; then
  CMD+=(--work_dir "$WORK_DIR" --devices "$DEVICES" --device_ratios "$DEVICE_RATIOS" \
        --codebook "$CODEBOOK" --resume)
else
  # dry-run intentionally previews the fresh command without executing it.
  CMD+=(--in_dir "$IN_DIR" --out_dir "$OUT_DIR" --work_dir "$WORK_DIR" \
        --bits "$BITS" --head_bits "$HEAD_BITS" --indexer_bits "$INDEXER_BITS" \
        --mtp_bits "$MTP_BITS" --cal_rows "$CAL_ROWS" --cal_cols "$CAL_COLS" \
        --shard_size "$SHARD_SIZE_MB" --checkpoint_interval "$CHECKPOINT_INTERVAL" \
        --devices "$DEVICES" --device_ratios "$DEVICE_RATIOS" \
        --codebook "$CODEBOOK")
  is_true "$HQ" && CMD+=(--hq)
fi
is_true "$PARALLEL_MODE" && CMD+=(--parallel_mode)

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
  echo "CUDA_HOME: $CUDA_HOME"
  echo "TORCH_CUDA_ARCH_LIST: $TORCH_CUDA_ARCH_LIST"
  echo "PYTORCH_CUDA_ALLOC_CONF: $PYTORCH_CUDA_ALLOC_CONF"
  echo "POWER_LIMITS: $POWER_LIMITS"
  echo
  "$PYTHON" - <<'PY' || true
import os
import torch
from exllamav3.model.config import Config

print("torch", torch.__version__, "cuda", torch.version.cuda)
print("exllamav3", __import__("exllamav3").__file__)
print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("GLM_FORCE_BPW_GROUPS", os.environ.get("GLM_FORCE_BPW_GROUPS"))
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
try:
    cfg = Config.from_directory(os.environ["IN_DIR"])
    print("config", type(cfg).__name__, cfg.architecture, cfg.hidden_size, cfg.num_hidden_layers)
except Exception as exc:
    print("CONFIG LOAD FAILED:", repr(exc))
PY
} > "$LOG_DIR/metadata.txt" 2>&1

cp "$0" "$LOG_DIR/script_snapshot.sh" 2>/dev/null || true

echo "Repo:      $REPO_DIR"
echo "Input:     $IN_DIR"
echo "Output:    $OUT_DIR"
echo "Work:      $WORK_DIR"
echo "Log dir:   $LOG_DIR"
echo "Free OUT filesystem:  ${out_free_gib} GiB (existing OUT: ${out_existing_gib} GiB)"
echo "Free WORK filesystem: ${work_free_gib} GiB (existing WORK: ${work_existing_gib} GiB)"
echo "Space gate: $space_summary; minimum ${MIN_FREE_GIB} GiB"
echo "Visible physical GPUs: $CUDA_VISIBLE_DEVICES"
echo "Logical quant devices: $DEVICES"
echo "Device ratios: $DEVICE_RATIOS"
echo "Bits: $BITS  Head: $HEAD_BITS  Indexer: $INDEXER_BITS  MTP: $MTP_BITS"
echo "Codebook: $CODEBOOK"
echo "GLM_FORCE_BPW_GROUPS: ${GLM_FORCE_BPW_GROUPS-unset}"
echo "Calibration: rows=$CAL_ROWS cols=$CAL_COLS  HQ: $HQ  Parallel: $PARALLEL_MODE"
echo

printf 'Command:'
printf ' %q' "${CMD[@]}"
echo

if [[ "$MODE" == "dry-run" || "$MODE" == "--dry-run" ]]; then
  exit 0
fi

check_quant_gpus_free
apply_power_limits

if is_true "$ENABLE_NVIDIA_SMI_MONITORS"; then
  monitor_power & POWER_MONITOR_PID=$!
  monitor_snapshot & SNAP_MONITOR_PID=$!
fi
monitor_sync & SYNC_MONITOR_PID=$!
sleep 1

stdbuf -oL -eL "${CMD[@]}"
