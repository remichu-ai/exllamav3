#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# EXL3 quantization of the FULL GLM-5.2 model (GlmMoeDsaForCausalLM, 753B),
# targeting 4.0 bpw with the MUL1 codebook, on the RTX 5090 only, WITH a
# per-group bitrate override that pushes the small sensitive groups (attention +
# shared experts + dense MLP) to 8 bpw (near-lossless) while the MoE
# routed-expert mass stays at 4 bpw.
#
# This is a SOURCE quant, not a runnable inference model. 4.0 bpw = ~380 GB
# weights, which exceeds the rig's 344 GB VRAM. Its purpose is to provide
# high-precision (8 bpw) candidates for the small groups when feeding
# measure_model.py / optimize_model.py (see util/recompile.py,
# exllamav3/conversion/optimize_model.py). The mixer will pull MoE experts from
# the existing 2.25/3.0 sources and attention/shared/dense from THIS 4.0 source.
#
# THE OVERRIDE: GLM_FORCE_BPW_GROUPS="8:attn,shared,dense" (see
# exllamav3/conversion/allocation.py, create_q_strategy). Default OFF, so this
# env is the only thing that activates it. It forces:
#   - MLA attention projections (q_a/q_b/kv_a_proj_with_mqa/kv_b/o_proj) -> 8
#   - shared experts (gate/up/down)                                   -> 8
#   - dense MLP, layers 0..first_k_dense_replace-1 (gate/up/down)    -> 8
# and leaves untouched:
#   - MoE routed experts                                             -> 4 (base)
#   - DSA indexer (.indexer.* excluded from "attn")                  -> 6 (indexer_bits)
#   - lm_head                                                        -> 8 (head_bits)
#   - MTP block                                                      -> 8 (mtp_bits)
# Verified via GLM/preview_force_bpw_strategy.py (CPU-only, no GPU):
#   624 tensors forced to 8 bpw; est 4.089 avg bpw, 378.8 GB quantized.
# attn+shared+dense is only ~2.2% of params (~16.4 B), so 6->8 costs ~4 GB;
# the source size is set almost entirely by the MoE base.
#
# ALWAYS run via this script (fresh/resume/auto) so GLM_FORCE_BPW_GROUPS is set
# on resume too -- the strategy is recomputed on resume, and a resume without
# the env would silently re-quantize attention/shared/dense at the base rate.
#
# Env: exl_glm (CUDA 13.2 / torch 2.12) -- NOT exl_minimax. Per repo AGENTS.md,
# GLM work uses exl_glm; its editable exllamav3 install points at this worktree.
# exllamav3_ext is already JIT-built for torch 2.12 in
# ~/.cache/torch_extensions/py312_cu132/exllamav3_ext (do NOT override
# TORCH_EXTENSIONS_DIR -- overriding forces a rebuild).
#
# -----------------------------------------------------------------------------
# DISK: this is the real constraint. The convert pipeline writes every layer's
# quantized tensors to $WORK_DIR/qtensors/ (accumulates to ~ the full output
# size) and only shards them into $OUT_DIR at the very end (compile step), where
# BOTH the ~380 GB qtensors AND the growing ~380 GB output coexist on disk.
#   => peak ~760 GB total at compile step.
#   => OUT and WORK are deliberately on the SAME filesystem (nvme2n1) to keep
#      the existing 3.0 models on ubuntu-extra untouched. nvme2n1 had ~814 GB
#      free (after clearing the stale 3.0 mul1 work dir), which covers the
#      ~760 GB peak with ~54 GB slack -- TIGHT. For a safe ~300 GB margin,
#      first clear the OTHER stale work dir (its output is complete at
#      /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-3.0bpw-idx6.0):
#        rm -rf /mnt/nvme2n1/gallama2/work/GLM-5.2-exl3-3.0bpw-idx-work   # +291 GB
#      That brings nvme2n1 to ~1105 GB free. The MIN_FREE_GIB guard below
#      protects against the coexistence peak; lower it only if you split
#      OUT/WORK across filesystems (not possible here -- the other mounts are
#      too small for a ~380 GB side).
#   => The BF16 source IN_DIR stays on / (read-only, needs no free space).
#
# -----------------------------------------------------------------------------
# GPUs (QUANT only): RTX 5090 (physical 7, 32 GB; Blackwell SM 12.0).
#   logical 0 = physical GPU 7 = RTX 5090, 32 GB
# *** The RTX 5090 must be FREE before launching (calibration loads each layer
#     onto logical device 0). To use a different physical GPU, override
#     VISIBLE_DEVICES and keep DEVICES=0 / DEVICE_RATIOS=1. ***
# Quant streams one transformer module (layer) at a time onto logical device 0
# for calibration and linear quantization.
#
# INFERENCE / DEV (not this script): 4.0 bpw = ~380 GB weights -- DOES NOT FIT
# the 344 GB rig. This quant is a mixing SOURCE only. The decompressed MLA cache
# (4.87 MiB/token) applies today.
#
# Usage:
#   ./quantize_glm5_2_full_4.0bpw_mul1_hq8_2xrtx6000.sh fresh    # first run
#   ./quantize_glm5_2_full_4.0bpw_mul1_hq8_2xrtx6000.sh resume   # continue interrupted
#   ./quantize_glm5_2_full_4.0bpw_mul1_hq8_2xrtx6000.sh auto     # resume if work exists, else fresh
#   ./quantize_glm5_2_full_4.0bpw_mul1_hq8_2xrtx6000.sh dry-run  # print command only
#
# Useful overrides:
#   VISIBLE_DEVICES=7 ./... fresh            # default: physical RTX 5090 only
#   FORCE_BPW_GROUPS="8:attn,shared" ./... fresh   # drop dense from the override
#   FORCE_BPW="" ./... fresh                       # disable override (plain 4.0 mul1)
#   SET_POWER_LIMITS=0 ./... fresh                 # skip power-limit changes
# =============================================================================

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/home/remichu/miniconda3/envs/exl_glm/bin/python}"

# Full BF16 source model (on / filesystem)
IN_DIR="${IN_DIR:-/home/remichu/gallama/models/GLM-5.2-Full}"
# Output quant on nvme2n1 (same FS as WORK -- see DISK section above). The -hq8
# suffix marks this as the 4.0 base + 8-bit group override variant.
OUT_DIR="${OUT_DIR:-/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-4.0bpw-idx${INDEXER_BITS:-6}.0-mul1-hq8}"
WORK_DIR="${WORK_DIR:-/mnt/nvme2n1/gallama2/work/GLM-5.2-exl3-4.0bpw-idx-mul1-hq8-work}"

# Codebook: mul1 enables the fused int8-activation GEMV kernel at inference and
# keeps this source format-compatible with the existing mul1 sources for mixing.
CODEBOOK="${CODEBOOK:-mul1}"
if [[ "$CODEBOOK" != "mul1" ]]; then
  echo "WARNING: CODEBOOK=$CODEBOOK on a mul1-named script. Are you sure?" >&2
  echo "         Set CODEBOOK=mul1 explicitly to silence this, or use the mcg script." >&2
  sleep 5
fi

BITS="${BITS:-4.0}"
HEAD_BITS="${HEAD_BITS:-8}"
INDEXER_BITS="${INDEXER_BITS:-6}"
MTP_BITS="${MTP_BITS:-8}"
SHARD_SIZE_MB="${SHARD_SIZE_MB:-8192}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-600}"
CAL_ROWS="${CAL_ROWS:-250}"
CAL_COLS="${CAL_COLS:-2048}"
HQ="${HQ:-1}"
# IMPORTANT: keep MUL1 quant serial. convert.py --parallel_mode corrupts
# layer0 MUL1 scale metadata (NaN/Inf .suh tensors), then layer1 Hessians
# become all-NaN and Cholesky fails. Serial MUL1 quant was verified on the
# 3.0 mul1 run (2026-07-07/08).
PARALLEL_MODE="${PARALLEL_MODE:-0}"

# The per-group bitrate override -- the whole point of this script.
# Forces attn/shared/dense to 8 bpw (near-lossless); MoE stays at the 4.0 base.
# Set FORCE_BPW="" to disable (plain 4.0 mul1). See header + allocation.py.
FORCE_BPW_GROUPS="${FORCE_BPW_GROUPS:-8:attn,shared,dense}"

# RTX 5090 only (physical 7, exposed as logical CUDA device 0).
VISIBLE_DEVICES="${VISIBLE_DEVICES:-7}"
DEVICES="${DEVICES:-0}"
DEVICE_RATIOS="${DEVICE_RATIOS:-1}"

# Power-limit the RTX 5090 to 430W.
# Disable with SET_POWER_LIMITS=0 .
SET_POWER_LIMITS="${SET_POWER_LIMITS:-1}"
POWER_LIMITS="${POWER_LIMITS:-7:430}"

# Single-FS peak (4.0 bpw qtensors + output coexisting on nvme2n1): ~760 GB.
# Default 780 = peak + headroom. nvme2n1 has ~814 GB free (or ~1105 after
# clearing the stale 3.0 mcg work dir -- see DISK section).
MIN_FREE_GIB="${MIN_FREE_GIB:-780}"
# Set SKIP_SPACE_CHECK=1 to bypass the OUT/WORK free-space guards below
# (e.g. when resuming a work dir that already holds intermediate quant data
# and you accept the coexistence-peak risk on disk).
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
# The per-group override (the whole point of this script). convert.py reads it
# via create_q_strategy. MUST be exported so the child convert.py process and
# any resume inherit it.
if [[ -n "$FORCE_BPW_GROUPS" ]]; then
  export GLM_FORCE_BPW_GROUPS="$FORCE_BPW_GROUPS"
else
  unset GLM_FORCE_BPW_GROUPS || true
fi
# CRITICAL for quantization: disable the absorbed-MLA path. The absorbed path
# folds q_b/kv_b/o into B_h/W_out_abs_h and does NOT call those linears'
# .forward(), so their GPTQ Hessians are never captured during calibration
# -> KeyError 'block.attn.qb'/'kvb'/'o' at quantize time. Absorbed is an
# INFERENCE optimization and is incompatible with Hessian capture. Quant MUST
# use the decompressed path (forward_nc). Verified on the 3.0 mul1 run.
export GLM_MLA_ABSORBED=0
# CRITICAL: exercise the DSA indexer forward during calibration so the indexer
# Linears (qbits_key="indexer_bits") capture GPTQ Hessians. Gated on
# GLM_DSA_SPARSE=1.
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
if [[ "$SKIP_SPACE_CHECK" == "1" || "$SKIP_SPACE_CHECK" == "true" || "$SKIP_SPACE_CHECK" == "yes" ]]; then
  echo "Skipping OUT/WORK free-space checks (SKIP_SPACE_CHECK=$SKIP_SPACE_CHECK). out reusable ${out_reusable_gib} GiB, work reusable ${work_reusable_gib} GiB, min ${MIN_FREE_GIB} GiB."
else
  if (( out_reusable_gib < MIN_FREE_GIB )); then echo "Not enough free/reusable space for OUT_DIR: ${out_reusable_gib} GiB < ${MIN_FREE_GIB} GiB (free ${out_free_gib} GiB, existing ${out_existing_gib} GiB)" >&2; echo "Tip: rm -rf /mnt/nvme2n1/gallama2/work/GLM-5.2-exl3-3.0bpw-idx-work  # +291 GB stale" >&2; exit 1; fi
  if (( work_reusable_gib < MIN_FREE_GIB )); then echo "Not enough free/reusable space for WORK_DIR: ${work_reusable_gib} GiB < ${MIN_FREE_GIB} GiB (free ${work_free_gib} GiB, existing ${work_existing_gib} GiB)" >&2; echo "Tip: rm -rf /mnt/nvme2n1/gallama2/work/GLM-5.2-exl3-3.0bpw-idx-work  # +291 GB stale" >&2; exit 1; fi
fi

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
print("GLM_FORCE_BPW_GROUPS", os.environ.get("GLM_FORCE_BPW_GROUPS"))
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
echo "Bits: $BITS  Head bits: $HEAD_BITS  Indexer bits: $INDEXER_BITS  MTP bits: $MTP_BITS"
echo "Codebook: $CODEBOOK  (mul1 enables the EXL3_INT8_GEMV int8-activation kernel at inference)"
if [[ -n "$FORCE_BPW_GROUPS" ]]; then
  echo "Group override: GLM_FORCE_BPW_GROUPS=$FORCE_BPW_GROUPS  (attn/shared/dense -> 8 bpw near-lossless; MoE -> $BITS base)"
else
  echo "Group override: DISABLED (plain ${BITS} mul1)"
fi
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
