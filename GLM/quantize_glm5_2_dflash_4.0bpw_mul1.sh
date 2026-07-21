#!/usr/bin/env bash
set -euo pipefail

# Quantize only the independently loaded GLM-5.2 DFlash modules. The DFlash
# architecture does not instantiate embed_tokens or lm_head, so compile omits
# those duplicate target tensors and runtime borrows both from the attached
# target model.

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/home/remichu/miniconda3/envs/exl_glm/bin/python}"
IN_DIR="${IN_DIR:-/home/remichu/gallama/models/GLM-5.2-FP8-DFlash}"
OUT_DIR="${OUT_DIR:-/mnt/nvme2n1/gallama2/models/GLM-5.2-DFlash-exl3-4.0bpw-mul1}"
WORK_DIR="${WORK_DIR:-/mnt/nvme2n1/gallama2/work/GLM-5.2-DFlash-exl3-4.0bpw-mul1-work}"
PROVENANCE_FILE="$REPO_DIR/GLM/dflash_source_artifact_2026-07-11.json"

EXPECTED_MODEL_SHA256="4801e62be0c6a4a0f82093c7b1158b8d7dd78d28c0892b48361a6965b6cef2a2"
EXPECTED_TOKENIZER_SHA256="19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d"

BITS="${BITS:-4.0}"
CODEBOOK="${CODEBOOK:-mul1}"
VISIBLE_DEVICES="${VISIBLE_DEVICES:-0,6,7}"
DEVICES="${DEVICES:-0,1,2}"
DEVICE_RATIOS="${DEVICE_RATIOS:-1,1,1}"
SHARD_SIZE_MB="${SHARD_SIZE_MB:-2048}"
MIN_FREE_GIB="${MIN_FREE_GIB:-20}"
MODE="${1:-fresh}"

if [[ "$BITS" != "4.0" && "$BITS" != "4" ]]; then
  echo "This launcher is pinned to the first 4.0 bpw DFlash candidate; got BITS=$BITS" >&2
  exit 1
fi
if [[ "$CODEBOOK" != "mul1" ]]; then
  echo "This launcher is pinned to the MUL1 codebook; got CODEBOOK=$CODEBOOK" >&2
  exit 1
fi
if [[ "$MODE" != "fresh" && "$MODE" != "dry-run" ]]; then
  echo "Usage: $0 {fresh|dry-run}" >&2
  echo "DFlash uncalibrated conversion is not resumable; restart in empty paths after interruption." >&2
  exit 1
fi
if [[ ! -x "$PYTHON" ]]; then
  echo "Python not found or not executable: $PYTHON" >&2
  exit 1
fi
if [[ ! -f "$IN_DIR/model.safetensors" || ! -f "$IN_DIR/config.json" ]]; then
  echo "Incomplete input model: $IN_DIR" >&2
  exit 1
fi

model_sha256="$(sha256sum "$IN_DIR/model.safetensors" | awk '{print $1}')"
tokenizer_sha256="$(sha256sum "$IN_DIR/tokenizer.json" | awk '{print $1}')"
if [[ "$model_sha256" != "$EXPECTED_MODEL_SHA256" ]]; then
  echo "Source model SHA-256 mismatch: $model_sha256" >&2
  exit 1
fi
if [[ "$tokenizer_sha256" != "$EXPECTED_TOKENIZER_SHA256" ]]; then
  echo "Source tokenizer SHA-256 mismatch: $tokenizer_sha256" >&2
  exit 1
fi

has_content() {
  [[ -e "$1" ]] && [[ -n "$(find "$1" -mindepth 1 -print -quit 2>/dev/null)" ]]
}

free_gib_for_path() {
  local path="$1"
  local parent
  parent="$(dirname "$path")"
  while [[ ! -e "$parent" && "$parent" != "/" ]]; do
    parent="$(dirname "$parent")"
  done
  df -Pk "$parent" | awk 'NR == 2 { printf "%.0f", $4 / 1024 / 1024 }'
}

if has_content "$OUT_DIR" || has_content "$WORK_DIR"; then
  echo "Refusing to overwrite a non-empty output or work directory." >&2
  echo "OUT_DIR:  $OUT_DIR" >&2
  echo "WORK_DIR: $WORK_DIR" >&2
  exit 1
fi

free_gib="$(free_gib_for_path "$WORK_DIR")"
if (( free_gib < MIN_FREE_GIB )); then
  echo "Insufficient free disk: ${free_gib} GiB < ${MIN_FREE_GIB} GiB" >&2
  exit 1
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$VISIBLE_DEVICES"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1
export MAX_JOBS="${MAX_JOBS:-4}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.2}"
export CUDA_PATH="$CUDA_HOME"
PYTHON_BIN_DIR="$(dirname "$PYTHON")"
export PATH="$CUDA_HOME/bin:$PYTHON_BIN_DIR:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE

CMD=(
  "$PYTHON" convert.py
  --in_dir "$IN_DIR"
  --out_dir "$OUT_DIR"
  --work_dir "$WORK_DIR"
  --bits "$BITS"
  --shard_size "$SHARD_SIZE_MB"
  --devices "$DEVICES"
  --device_ratios "$DEVICE_RATIOS"
  --codebook "$CODEBOOK"
)

echo "===== GLM-5.2 DFlash 4.0bpw MUL1 conversion ====="
date --iso-8601=seconds
echo "Repo commit: $(git -C "$REPO_DIR" rev-parse HEAD)"
echo "Input:       $IN_DIR"
echo "Output:      $OUT_DIR"
echo "Work:        $WORK_DIR"
echo "Source SHA:  $model_sha256"
echo "Tokenizer:   $tokenizer_sha256"
echo "Free disk:   ${free_gib} GiB"
echo "Physical GPUs: $CUDA_VISIBLE_DEVICES"
echo "Logical devices: $DEVICES (ratios $DEVICE_RATIOS)"
echo "Bits/codebook: $BITS / $CODEBOOK"
echo "Parallel mode: disabled"
echo "Allocator: $PYTORCH_CUDA_ALLOC_CONF"
nvidia-smi -L
printf 'Command:'
printf ' %q' "${CMD[@]}"
echo

if [[ "$MODE" == "dry-run" ]]; then
  exit 0
fi

mkdir -p "$(dirname "$OUT_DIR")" "$WORK_DIR"
cd "$REPO_DIR"
"${CMD[@]}"

cp "$PROVENANCE_FILE" "$OUT_DIR/source_artifact.json"

echo "===== compile/load validation ====="
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -c \
  "from exllamav3 import Config, Model; p='$OUT_DIR'; c=Config.from_directory(p); m=Model.from_config(c); m.load(device=0, progressbar=True); print(type(c).__name__, c.architecture, c.block_size, sorted(m.draft_verifier_params['export_state_layers'])); print('load_complete', sum(x.weights_numel() for x in m.modules)); m.unload()"

"$PYTHON" -c \
  "from glob import glob; from safetensors import safe_open; fs=glob('$OUT_DIR/*.safetensors'); ks=[k for p in fs for k in safe_open(p, framework='pt', device='cpu').keys()]; forbidden={'embed_tokens.weight', 'lm_head.weight'}; found=sorted(forbidden.intersection(ks)); assert not found, f'unexpected duplicate target tensors: {found}'; print('compiled_tensor_count', len(ks)); print('duplicate_target_tensors', found)"

du -sh "$OUT_DIR" "$WORK_DIR"
echo "Conversion and standalone tensor-load validation complete."
