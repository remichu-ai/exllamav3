#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# EXL3 quantization of the FULL GLM-5.2 model (GlmMoeDsaForCausalLM, 753B),
# targeting 3.0 bpw with the MUL1 codebook, on the two RTX PRO 6000 Blackwell
# cards plus RTX 5090.
#
# This is the mul1 variant of quantize_glm5_2_full_3.0bpw_2xrtx6000.sh. The
# ONLY model-format difference vs the mcg baseline is the codebook: mul1
# (-cb mul1). Everything else (bitrate, indexer bits, calibration,
# device split, env, disk gating) is identical.
#
# WHY MUL1: the mul1 codebook (decode via __dp4a byte-sum of idx*0x83DCD12D)
# is what enables the new fused int8-activation GEMV kernel (EXL3_INT8_GEMV=1/2,
# upstream commits 701656d / 59e76bd / 9fe8b47 / 2f297e4, landed 2026-07-05/06).
# At our K=3 the int8 path is documented at ~-22% GEMV wall time on RTX 3090
# (SM86, our decode-bottleneck tail GPUs). mcg CANNOT use this kernel — its
# decode is lop3-based and cannot fold into dp4a. See codebook.cuh.
#
# QUALITY NOTE: mul1 and mcg are different codebooks that produce different
# fp16 value distributions at the same bitrate. mul1 is not strictly better or
# worse in PPL/KLD; it trades a slightly different quantization error profile
# for the int8 GEMV speedup. Run the AGENTS.md-mandated quality gate (coherent
# greedy generation + unique= token count) before promoting this over the mcg
# baseline. Also run eval/model_diff.py against the BF16 source to compare KLD.
#
# Env: exl_glm (CUDA 13.2 / torch 2.12) — NOT exl_minimax. Per repo AGENTS.md,
# GLM work uses exl_glm; its editable exllamav3 install points at this worktree.
# exllamav3_ext is already JIT-built for torch 2.12 in
# ~/.cache/torch_extensions/py312_cu132/exllamav3_ext (do NOT override
# TORCH_EXTENSIONS_DIR — overriding forces a rebuild).
#
# -----------------------------------------------------------------------------
# DISK: this is the real constraint. The convert pipeline writes every layer's
# quantized tensors to $WORK_DIR/qtensors/ (accumulates to ~ the full output
# size) and only shards them into $OUT_DIR at the very end (compile step), where
# BOTH the ~272 GB qtensors AND the growing ~272 GB output coexist on disk.
#   => peak ~544 GB total at compile step.
#   => NORMAL guidance is OUT and WORK on DIFFERENT filesystems (each ~300 GB).
#      But here BOTH are deliberately on the SAME filesystem (nvme2n1) so the
#      existing mcg 3.0bpw on ubuntu-extra is preserved untouched. The single-FS
#      peak (~544 GB) fits on nvme2n1: 770 GB free as of 2026-07-06 → ~226 GB
#      slack. The stale 3.0bpw work dir GLM-5.2-exl3-3.0bpw-idx-work (291 GB) can
#      be removed to widen the slack to ~517 GB if desired.
#   => MIN_FREE_GIB defaults to 560 (the single-FS peak + headroom) so the disk
#      guard protects against the coexistence peak rather than the per-path 300 GB.
#      If you split OUT/WORK across filesystems again, lower MIN_FREE_GIB to 300.
#      The BF16 source IN_DIR stays on / (read-only, needs no free space).
#
# -----------------------------------------------------------------------------
# GPUs (QUANT only): the two RTX PRO 6000 Blackwell (physical 0 and 6, 96 GB)
# plus the RTX 5090 (physical 7, 32 GB). All three are Blackwell (SM 12.0).
#   logical 0 = physical GPU 0  = RTX PRO 6000 Blackwell, 96 GB
#   logical 1 = physical GPU 6  = RTX PRO 6000 Blackwell, 96 GB
#   logical 2 = physical GPU 7  = RTX 5090, 32 GB
# Quant streams one transformer module (layer) at a time onto device 0 for
# calibration, then distributes the linear quantization work equally across
# all visible GPUs (equal DEVICE_RATIOS).
#
# INFERENCE / DEV (not this script): 3.0 bpw = ~282 GB weights. Loading across
# ALL 5 GPUs (272 GB total) would OOM at this bpw — dev inference needs more
# VRAM or a lower bpw. This quant is primarily for testing the int8 GEMV path
# on a mul1 model. The decompressed MLA cache (4.87 MiB/token) applies today.
#
# Usage:
#   ./quantize_glm5_2_full_3.0bpw_mul1_2xrtx6000.sh fresh    # first run
#   ./quantize_glm5_2_full_3.0bpw_mul1_2xrtx6000.sh resume   # continue interrupted
#   ./quantize_glm5_2_full_3.0bpw_mul1_2xrtx6000.sh auto     # resume if work exists, else fresh
#   ./quantize_glm5_2_full_3.0bpw_mul1_2xrtx6000.sh dry-run  # print command only
#
# Useful overrides:
#   BITS=2.5 ./quantize_glm5_2_full_3.0bpw_mul1_2xrtx6000.sh fresh
#   WORK_DIR=/mnt/ubuntu-extra/.../work ./... fresh   # if you free space there
#   SET_POWER_LIMITS=0 ./... fresh   # skip power-limit changes
# =============================================================================

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/home/remichu/miniconda3/envs/exl_glm/bin/python}"

# Full BF16 source model (on / filesystem)
IN_DIR="${IN_DIR:-/home/remichu/gallama/models/GLM-5.2-Full}"
# Output quant: deliberately on nvme2n1 (same FS as WORK — see DISK section
# above) so the existing mcg 3.0bpw at ubuntu-extra is preserved untouched.
# Name is distinct from the mcg baseline (-mul1 suffix + different models root).
# The mcg 3.0bpw stays at /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-3.0bpw-idx6.0.
OUT_DIR="${OUT_DIR:-/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx${INDEXER_BITS:-6}.0-mul1}"
WORK_DIR="${WORK_DIR:-/mnt/nvme2n1/gallama2/work/GLM-5.2-exl3-3.0bpw-idx-mul1-work}"

# Codebook: mul1 is the whole point of this script. Keep it explicit even though
# new convert_model.py jobs now default to mul1, so an override cannot silently
# produce another mcg copy. Override only if you know why.
CODEBOOK="${CODEBOOK:-mul1}"
if [[ "$CODEBOOK" != "mul1" ]]; then
  echo "WARNING: CODEBOOK=$CODEBOOK on a mul1-named script. Are you sure?" >&2
  echo "         This script's output dir and rationale assume mul1." >&2
  echo "         Set CODEBOOK=mul1 explicitly to silence this, or use the mcg script." >&2
  sleep 5
fi

BITS="${BITS:-3.0}"
HEAD_BITS="${HEAD_BITS:-8}"
INDEXER_BITS="${INDEXER_BITS:-6}"
SHARD_SIZE_MB="${SHARD_SIZE_MB:-8192}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-600}"
CAL_ROWS="${CAL_ROWS:-250}"
CAL_COLS="${CAL_COLS:-2048}"
HQ="${HQ:-1}"
# IMPORTANT: keep MUL1 quant serial. convert.py --parallel_mode corrupts
# layer0 MUL1 scale metadata (NaN/Inf .suh tensors), then layer1 Hessians
# become all-NaN and Cholesky fails. Serial MUL1 quant was verified through
# layers 0/1/2 on 2026-07-07.
PARALLEL_MODE="${PARALLEL_MODE:-0}"

# Two RTX 6000 (physical 0,6) + RTX 5090 (physical 7).
VISIBLE_DEVICES="${VISIBLE_DEVICES:-0,6,7}"
DEVICES="${DEVICES:-0,1,2}"
# Equal split.
DEVICE_RATIOS="${DEVICE_RATIOS:-1,1,1}"

# Power-limit all quant GPUs to 430W.
# Disable with SET_POWER_LIMITS=0 .
SET_POWER_LIMITS="${SET_POWER_LIMITS:-1}"
POWER_LIMITS="${POWER_LIMITS:-0:430,6:430,7:430}"

# Single-FS peak (3.0 bpw qtensors + output coexisting on nvme2n1): ~544 GB.
# Default 560 = peak + headroom. Lower to 300 if you split OUT/WORK across FSes.
MIN_FREE_GIB="${MIN_FREE_GIB:-560}"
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

used_gib_for_path() {
  [[ -e "$1" ]] || { echo 0; return; }
  du -sk "$1" | awk '{ printf "%.0f", $1 / 1024 / 1024 }'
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
  echo "Input model directory not found: $IN_DIR" >&2; exit 1
fi

if [[ "$MODE" == "fresh" || "$MODE" == "--fresh" ]]; then
  if has_content "$OUT_DIR" || has_content "$WORK_DIR"; then
    echo "fresh mode refuses to overwrite non-empty output/work directory." >&2
    echo "OUT_DIR:  $OUT_DIR" >&2; echo "WORK_DIR: $WORK_DIR" >&2
    echo "Move/remove them manually, or run with 'resume'/'auto'/'dry-run'." >&2; exit 1
  fi
fi

# 'auto': resume if work dir already has a job, else fresh.
if [[ "$MODE" == "auto" || "$MODE" == "--auto" ]]; then
  if has_content "$WORK_DIR" && \
     [[ -n "$(find "$WORK_DIR" -maxdepth 2 -type f \( -name 'job.json' -o -name 'args.json' -o -name '*.safetensors' \) -print -quit 2>/dev/null)" ]]; then
    MODE="resume"
  else
    MODE="fresh"
  fi
  echo "auto -> $MODE"
fi

mkdir -p "$(dirname "$OUT_DIR")" "$WORK_DIR" "$LOG_DIR"
cd "$REPO_DIR"

exec > >(stdbuf -oL tee -a "$MAIN_LOG") 2>&1

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$VISIBLE_DEVICES"
export PYTHONUNBUFFERED=1
export MAX_JOBS="${MAX_JOBS:-4}"
export IN_DIR OUT_DIR WORK_DIR
# CRITICAL for quantization: disable the absorbed-MLA path. The absorbed path
# (Phase 2.1 Step 4a) folds q_b/kv_b/o into B_h/W_out_abs_h and does NOT call
# those linears' .forward(), so their GPTQ Hessians are never captured during
# calibration -> KeyError 'block.attn.qb'/'kvb'/'o' at quantize time. Absorbed is
# an INFERENCE optimization (needs all projection weights live) and is
# incompatible with Hessian capture. Quant MUST use the decompressed path
# (forward_nc), which forwards all 5 projections -> all 4 qmaps captured.
# Verified: minimodel repro without this = KeyError; with it = all qmaps captured.
export GLM_MLA_ABSORBED=0
# CRITICAL for Step 2: exercise the DSA indexer forward during calibration so the
# indexer Linears (qbits_key="indexer_bits") capture GPTQ Hessians. Without this,
# the indexer weights load but never run a forward -> no Hessian -> conversion
# KeyError on the indexer group. The indexer forward is gated on GLM_DSA_SPARSE=1.
export GLM_DSA_SPARSE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# exl_glm = CUDA 13.2 / torch 2.12. Do NOT set TORCH_EXTENSIONS_DIR: the default
# ~/.cache/torch_extensions already holds the built py312_cu132 exllamav3_ext.
CUDA_TOOLKIT="${CUDA_TOOLKIT:-/usr/local/cuda-13.2}"
export CUDA_HOME="$CUDA_TOOLKIT" CUDA_PATH="$CUDA_TOOLKIT"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE

# Ensure conda env bin is on PATH (ninja for JIT extension rebuild)
export PATH="$(dirname "$PYTHON"):$PATH"

# Remove stale extension cache only if a previous build was aborted (lock file left behind)
if [[ -f ~/.cache/torch_extensions/py312_cu132/exllamav3_ext/lock ]]; then
  echo "Stale JIT extension lock detected, clearing cache for clean rebuild..." >&2
  rm -rf ~/.cache/torch_extensions/py312_cu132/exllamav3_ext 2>/dev/null || true
fi

out_free_gib="$(free_gib_for_path "$OUT_DIR")"
work_free_gib="$(free_gib_for_path "$WORK_DIR")"
out_existing_gib="$(used_gib_for_path "$OUT_DIR")"
work_existing_gib="$(used_gib_for_path "$WORK_DIR")"
out_reusable_gib=$((out_free_gib + out_existing_gib))
work_reusable_gib=$((work_free_gib + work_existing_gib))
if (( out_reusable_gib < MIN_FREE_GIB )); then echo "Not enough free/reusable space for OUT_DIR: ${out_reusable_gib} GiB < ${MIN_FREE_GIB} GiB (free ${out_free_gib} GiB, existing ${out_existing_gib} GiB)" >&2; exit 1; fi
if (( work_reusable_gib < MIN_FREE_GIB )); then echo "Not enough free/reusable space for WORK_DIR: ${work_reusable_gib} GiB < ${MIN_FREE_GIB} GiB (free ${work_free_gib} GiB, existing ${work_existing_gib} GiB)" >&2; exit 1; fi

monitor_power() {
  echo "sample_time,index,name,pci.bus.id,power.draw.w,power.limit.w,temperature.gpu.c,utilization.gpu.percent,memory.used.mib,memory.total.mib" > "$POWER_LOG"
  while true; do
    local now; now="$(date --iso-8601=seconds)"
    nvidia-smi --query-gpu=index,name,pci.bus_id,power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used,memory.total \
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
  # Keep --codebook explicit so this mul1-named launcher verifies its policy on
  # resume. convert.py now preserves a recorded codebook when this flag is
  # omitted, avoiding the former silent mcg/mul1 hybrid failure mode.
  CMD+=(--work_dir "$WORK_DIR" --devices "$DEVICES" --device_ratios "$DEVICE_RATIOS" \
        --codebook "$CODEBOOK" --resume)
elif [[ "$MODE" == "fresh" || "$MODE" == "--fresh" ]]; then
  CMD+=(--in_dir "$IN_DIR" --out_dir "$OUT_DIR" --work_dir "$WORK_DIR" \
        --bits "$BITS" --head_bits "$HEAD_BITS" --indexer_bits "$INDEXER_BITS" \
        --cal_rows "$CAL_ROWS" --cal_cols "$CAL_COLS" \
        --shard_size "$SHARD_SIZE_MB" --checkpoint_interval "$CHECKPOINT_INTERVAL" \
        --devices "$DEVICES" --device_ratios "$DEVICE_RATIOS" \
        --codebook "$CODEBOOK")
elif [[ "$MODE" == "dry-run" || "$MODE" == "--dry-run" ]]; then
  CMD+=(--work_dir "$WORK_DIR" --devices "$DEVICES" --device_ratios "$DEVICE_RATIOS" \
        --codebook "$CODEBOOK" --resume)
else
  echo "Unsupported mode: $MODE. Use one of: fresh, resume, auto, dry-run" >&2; exit 1
fi

if [[ "$MODE" == "fresh" || "$MODE" == "--fresh" ]]; then
  [[ "$HQ" != "0" && "$HQ" != "false" && "$HQ" != "no" ]] && CMD+=(--hq)
fi
[[ "$PARALLEL_MODE" != "0" && "$PARALLEL_MODE" != "false" && "$PARALLEL_MODE" != "no" ]] && CMD+=(--parallel_mode)

{
  echo "===== run metadata ====="; date --iso-8601=seconds; hostname; echo
  nvidia-smi -L || true; echo
  nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,power.limit --format=csv || true; echo
  echo "Python: $PYTHON"; echo "CUDA_HOME: $CUDA_HOME"; echo "TORCH_CUDA_ARCH_LIST: $TORCH_CUDA_ARCH_LIST"
  echo "PYTORCH_CUDA_ALLOC_CONF: $PYTORCH_CUDA_ALLOC_CONF"; echo "POWER_LIMITS: $POWER_LIMITS"; echo
  "$PYTHON" - <<'PY' || true
import os, torch
from exllamav3.model.config import Config
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("exllamav3", __import__("exllamav3").__file__)
print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
try:
    cfg = Config.from_directory(os.environ["IN_DIR"])
    print("config", type(cfg).__name__, cfg.architecture, cfg.hidden_size, cfg.num_hidden_layers)
except Exception as e:
    print("CONFIG LOAD FAILED:", repr(e))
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
echo "Free OUT filesystem:  ${out_free_gib} GiB (existing OUT: ${out_existing_gib} GiB, reusable: ${out_reusable_gib} GiB)"
echo "Free WORK filesystem: ${work_free_gib} GiB (existing WORK: ${work_existing_gib} GiB, reusable: ${work_reusable_gib} GiB)"
echo "Visible physical GPUs: $CUDA_VISIBLE_DEVICES"
echo "Logical quant devices: $DEVICES"
echo "Device ratios: $DEVICE_RATIOS"
echo "Bits: $BITS  Head bits: $HEAD_BITS  Indexer bits: $INDEXER_BITS"
echo "Codebook: $CODEBOOK  (mul1 enables the EXL3_INT8_GEMV int8-activation kernel at inference)"
echo "Calibration: rows=$CAL_ROWS cols=$CAL_COLS  HQ: $HQ  Parallel: $PARALLEL_MODE"
echo

if [[ "$MODE" == "dry-run" || "$MODE" == "--dry-run" ]]; then
  printf 'Command:'; printf ' %q' "${CMD[@]}"; echo
  exit 0
fi

printf 'Command:'; printf ' %q' "${CMD[@]}"; echo
echo

apply_power_limits
stdbuf -oL -eL "${CMD[@]}"
