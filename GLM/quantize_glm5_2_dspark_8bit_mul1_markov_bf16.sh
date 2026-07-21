#!/usr/bin/env bash
set -euo pipefail

# GLM-5.2 DSpark accuracy-first quantization policy:
#   - fc + five-layer Qwen3 backbone: EXL3 8-bit MUL1
#   - checkpoint lm_head:             EXL3 8-bit MUL1
#   - checkpoint embed_tokens:        BF16
#   - markov_w1 token lookup:         BF16
#   - markov_w2 vocab projection:     BF16
#   - confidence head:                BF16, executed in shadow mode
#   - norms:                          BF16

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/home/remichu/miniconda3/envs/exl_glm/bin/python}"
IN_DIR="${IN_DIR:-/mnt/nvme2n1/gallama2/models/GLM-5.2-speculator.dspark}"
OUT_DIR="${OUT_DIR:-/mnt/nvme2n1/gallama2/models/GLM-5.2-DSpark-exl3-8bit-mul1-markov-bf16}"
WORK_DIR="${WORK_DIR:-/mnt/nvme2n1/gallama2/work/GLM-5.2-DSpark-exl3-8bit-mul1-markov-bf16-work}"
PROVENANCE_FILE="${PROVENANCE_FILE:-$REPO_DIR/GLM/dspark_source_artifact_2026-07-13.json}"
LOG_FILE="${LOG_FILE:-/home/remichu/logs/glm52-dspark-8bit-markov-bf16-quant.log}"

EXPECTED_MODEL_SHA256="${EXPECTED_MODEL_SHA256:-f37949296ef25ea6549dbb81d3d3f4f5084a70358d26bd16a10ef42fa328311c}"
EXPECTED_REVISION="${EXPECTED_REVISION:-a278cc09c65def2b23cabb6d2273d911a811135e}"

BITS="${BITS:-8}"
HEAD_BITS="${HEAD_BITS:-8}"
CODEBOOK="${CODEBOOK:-mul1}"
VISIBLE_DEVICES="${VISIBLE_DEVICES:-0,6,7}"
DEVICES="${DEVICES:-0,1,2}"
DEVICE_RATIOS="${DEVICE_RATIOS:-1,1,1}"
SHARD_SIZE_MB="${SHARD_SIZE_MB:-2048}"
MIN_FREE_GIB="${MIN_FREE_GIB:-30}"
MODE="${1:-dry-run}"

if [[ "$BITS" != "8" && "$BITS" != "8.0" ]]; then
  echo "This launcher is pinned to 8-bit backbone/fc; got BITS=$BITS" >&2
  exit 1
fi
if [[ "$HEAD_BITS" != "8" ]]; then
  echo "lm_head must remain 8-bit in this launcher." >&2
  exit 1
fi
if [[ "$CODEBOOK" != "mul1" ]]; then
  echo "This launcher is pinned to the MUL1 codebook; got CODEBOOK=$CODEBOOK" >&2
  exit 1
fi
if [[ "$MODE" != "fresh" && "$MODE" != "dry-run" ]]; then
  echo "Usage: $0 {dry-run|fresh}" >&2
  echo "DSpark uncalibrated conversion is not resumable; restart with empty paths." >&2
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
if [[ ! -f "$PROVENANCE_FILE" ]]; then
  echo "Missing provenance file: $PROVENANCE_FILE" >&2
  exit 1
fi

model_sha256="$(sha256sum "$IN_DIR/model.safetensors" | awk '{print $1}')"
if [[ "$model_sha256" != "$EXPECTED_MODEL_SHA256" ]]; then
  echo "Source model SHA-256 mismatch: $model_sha256" >&2
  exit 1
fi

revision_file="$IN_DIR/.cache/huggingface/download/model.safetensors.metadata"
if [[ ! -f "$revision_file" ]]; then
  echo "Missing Hugging Face revision metadata: $revision_file" >&2
  exit 1
fi
source_revision="$(sed -n '1p' "$revision_file")"
if [[ "$source_revision" != "$EXPECTED_REVISION" ]]; then
  echo "Source revision mismatch: $source_revision" >&2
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

CMD=(
  "$PYTHON" convert.py
  --in_dir "$IN_DIR"
  --out_dir "$OUT_DIR"
  --work_dir "$WORK_DIR"
  --bits "$BITS"
  --head_bits "$HEAD_BITS"
  --shard_size "$SHARD_SIZE_MB"
  --devices "$DEVICES"
  --device_ratios "$DEVICE_RATIOS"
  --codebook "$CODEBOOK"
)

echo "===== GLM-5.2 DSpark quantization plan ====="
echo "Repo:         $REPO_DIR"
echo "Input:        $IN_DIR"
echo "Output:       $OUT_DIR"
echo "Work:         $WORK_DIR"
echo "Source SHA:   $model_sha256"
echo "HF revision:  $source_revision"
echo "Backbone/fc:  ${BITS}-bit $CODEBOOK"
echo "lm_head:      ${HEAD_BITS}-bit $CODEBOOK"
echo "embed_tokens: BF16 embedding lookup"
echo "markov_w1:    raw checkpoint BF16 tensor"
echo "markov_w2:    raw checkpoint BF16 tensor"
echo "confidence:   raw checkpoint BF16 weight+bias, executed in shadow mode"
echo "Physical GPUs: $VISIBLE_DEVICES"
echo "Logical devices: $DEVICES (ratios $DEVICE_RATIOS)"
printf 'Command:'
printf ' %q' "${CMD[@]}"
echo

if [[ "$MODE" == "dry-run" ]]; then
  echo "Dry run only: DSpark architecture preflight and conversion were not executed."
  exit 0
fi

if [[ -z "${TMUX:-}" ]]; then
  echo "Refusing to run a long conversion outside tmux." >&2
  echo "Example:" >&2
  echo "  tmux new-session -d -s glm52-dspark-quant '$0 fresh'" >&2
  exit 1
fi
if has_content "$OUT_DIR" || has_content "$WORK_DIR"; then
  echo "Refusing to overwrite a non-empty output or work directory." >&2
  echo "OUT_DIR:  $OUT_DIR" >&2
  echo "WORK_DIR: $WORK_DIR" >&2
  exit 1
fi

mkdir -p "$(dirname "$LOG_FILE")"
exec > >(tee -a "$LOG_FILE") 2>&1

free_gib="$(free_gib_for_path "$WORK_DIR")"
if (( free_gib < MIN_FREE_GIB )); then
  echo "Insufficient free disk: ${free_gib} GiB < ${MIN_FREE_GIB} GiB" >&2
  exit 1
fi

# Fail before creating output if DSpark support or any requested qbits mapping
# is absent. Important DSpark heads are deliberately retained in BF16.
PYTHONPATH="$REPO_DIR" "$PYTHON" - "$IN_DIR" <<'PY'
import sys

from exllamav3 import Config, Model
from exllamav3.modules import Embedding, Linear

source = sys.argv[1]
config = Config.from_directory(source)
assert config.architecture == "DSparkDraftModel", config.architecture
model = Model.from_config(config)
assert model.caps.get("uncalibrated_quantize"), "DSpark must use uncalibrated quantization"

def walk(module):
    yield module
    for child in getattr(module, "modules", ()):
        yield from walk(child)

all_modules = [child for root in model.modules for child in walk(root)]
linears = {module.key: module for module in all_modules if isinstance(module, Linear)}
embeddings = {module.key: module for module in all_modules if isinstance(module, Embedding)}

def one_suffix(modules, suffix):
    matches = [module for key, module in modules.items() if key.endswith(suffix)]
    assert len(matches) == 1, f"Expected one module ending in {suffix!r}, found {len(matches)}"
    return matches[0]

lm_head = one_suffix(linears, "lm_head")
embed_tokens = one_suffix(embeddings, "embed_tokens")
heavy = [module for module in linears.values() if module is not lm_head]

assert len(heavy) == 36, f"expected 36 heavy linears, found {len(heavy)}"
assert all(module.qmap is not None for module in heavy), "all heavy linears must be quantizable"
assert all(module.qbits_key == "bits" for module in heavy), "heavy linears must use base bits"
assert lm_head.qbits_key == "head_bits", f"lm_head must use head_bits, got {lm_head.qbits_key}"
assert embed_tokens.qmap is None, "embed_tokens must remain an unquantized Embedding"
raw_bf16 = {
    "embed_tokens.weight",
    "markov_head.markov_w1.weight",
    "markov_head.markov_w2.weight",
    "confidence_head.proj.weight",
    "confidence_head.proj.bias",
}
assert all(config.stc.has_tensor(key) for key in raw_bf16), "missing retained BF16 tensors"
assert tuple(model.output_head._compile_prefixes()) == (
    "lm_head",
    "markov_head.markov_w1",
    "markov_head.markov_w2",
    "confidence_head.proj",
)
print("DSpark preflight passed: 36 heavy + one head linear quantized; owned embedding/Markov/confidence raw BF16")
PY

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$VISIBLE_DEVICES"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="$REPO_DIR"
export PYTHONUNBUFFERED=1
export MAX_JOBS="${MAX_JOBS:-4}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.2}"
export CUDA_PATH="$CUDA_HOME"
PYTHON_BIN_DIR="$(dirname "$PYTHON")"
export PATH="$CUDA_HOME/bin:$PYTHON_BIN_DIR:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE

mkdir -p "$(dirname "$OUT_DIR")" "$WORK_DIR"

echo "===== GLM-5.2 DSpark conversion start ====="
date --iso-8601=seconds
repo_commit="$(git -C "$REPO_DIR" rev-parse HEAD)"
echo "Repo commit: $repo_commit"
echo "Free disk: ${free_gib} GiB"
echo "Allocator: $PYTORCH_CUDA_ALLOC_CONF"
nvidia-smi -L

cd "$REPO_DIR"
"${CMD[@]}"

cp "$PROVENANCE_FILE" "$OUT_DIR/source_artifact.json"

"$PYTHON" - "$OUT_DIR/conversion_metadata.json" "$repo_commit" "$model_sha256" "$source_revision" <<'PY'
import json
import sys

output, code_commit, source_sha256, source_revision = sys.argv[1:]
metadata = {
    "format_version": 1,
    "code_commit": code_commit,
    "source_sha256": source_sha256,
    "source_revision": source_revision,
    "codebook": "mul1",
    "quantized": {
        "heavy_linears": {"count": 36, "bits": 8},
        "lm_head": {"count": 1, "bits": 8},
    },
    "retained_bf16": [
        "embed_tokens.weight",
        "markov_head.markov_w1.weight",
        "markov_head.markov_w2.weight",
        "confidence_head.proj.weight",
        "confidence_head.proj.bias",
        "all norms",
    ],
}
with open(output, "w", encoding="utf-8") as handle:
    json.dump(metadata, handle, indent=2)
    handle.write("\n")
PY

echo "===== compiled tensor-policy validation ====="
"$PYTHON" - "$OUT_DIR" <<'PY'
import sys
from glob import glob

from safetensors import safe_open

output = sys.argv[1]
keys = []
for filename in glob(f"{output}/*.safetensors"):
    with safe_open(filename, framework="pt", device="cpu") as f:
        keys.extend(f.keys())

required_raw = {
    "embed_tokens.weight",
    "markov_head.markov_w1.weight",
    "markov_head.markov_w2.weight",
    "confidence_head.proj.weight",
    "confidence_head.proj.bias",
}
missing = sorted(required_raw.difference(keys))
assert not missing, f"Missing compiled DSpark tensors: {missing}"
mul1 = sorted(key for key in keys if key.endswith(".mul1"))
assert len(mul1) == 37, f"expected 37 quantized linears, found {len(mul1)}"
assert "fc.mul1" in mul1 and "lm_head.mul1" in mul1
for key in required_raw:
    prefix = key.removesuffix(".weight").removesuffix(".bias")
    assert not any(
        candidate.startswith(prefix + ".") and candidate.endswith(".mul1")
        for candidate in keys
    ), f"raw BF16 tensor was unexpectedly quantized: {key}"
print("compiled_tensor_count", len(keys))
print("quantized_linear_count", len(mul1))
print("retained_bf16_tensors", sorted(required_raw))
PY

echo "===== standalone load validation ====="
CUDA_VISIBLE_DEVICES=0 "$PYTHON" - "$OUT_DIR" <<'PY'
import sys

from exllamav3 import Config, Model

output = sys.argv[1]
config = Config.from_directory(output)
model = Model.from_config(config)
model.load(device=0, progressbar=True)
print(type(config).__name__, config.architecture, config.block_size)
print("export_state_layers", sorted(model.draft_verifier_params["export_state_layers"]))
print("load_complete", sum(module.weights_numel() for module in model.modules))
model.unload()
PY

du -sh "$OUT_DIR" "$WORK_DIR"
date --iso-8601=seconds
echo "Conversion and standalone tensor/load validation complete."
