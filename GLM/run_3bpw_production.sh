#!/usr/bin/env bash
set -euo pipefail

readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
readonly MODEL="/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8"
readonly GPU_MASK="0,6,7,2,1,3,4,5"
readonly GPU_MAP="cuda:0/1=RTX_PRO_6000,cuda:2=RTX_5090,cuda:3=RTX_4090,cuda:4-7=RTX_3090"
readonly PAGE_SIZE=256
readonly MAX_SUPPORTED_LENGTH=256000
readonly PRODUCTION_CACHE_CAPACITY=256256

usage() {
  cat <<'EOF'
Usage: bash GLM/run_3bpw_production.sh --length TOKENS [options]

Required:
  --length TOKENS        Prompt/context length (1..256000)

Options:
  --n-warm N             Untimed decode tokens (default: 4)
  --n-meas N             Timed decode tokens (default: 48)
  --natural-text         Use the benchmark's WikiText prompt
  --print-config         Resolve and print the profile without loading the model
  --diagnostic-override NAME=VALUE
                         Apply an explicit GLM_*/EXL3_* override after resolving
                         the profile. Marks the run non-production. Repeatable.
  -h, --help             Show this help

The launcher uses the validated 256256-slot Q8 production cache. The 256000-
token profile keeps the complete speed stack and 256 slots for benchmark warmup
and decode. Contexts above 256000 fail closed; use the separately validated
Gallama capacity profile for larger caches.
EOF
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 2
}

require_positive_int() {
  local label="$1"
  local value="$2"
  [[ "$value" =~ ^[0-9]+$ ]] && (( value > 0 )) || die "$label must be a positive integer (got '$value')"
}

length=""
n_warm=4
n_meas=48
natural_text=0
print_only=0
diagnostic_overrides=()

while (( $# )); do
  case "$1" in
    --length)
      (( $# >= 2 )) || die "--length requires a value"
      length="$2"
      shift 2
      ;;
    --n-warm)
      (( $# >= 2 )) || die "--n-warm requires a value"
      n_warm="$2"
      shift 2
      ;;
    --n-meas)
      (( $# >= 2 )) || die "--n-meas requires a value"
      n_meas="$2"
      shift 2
      ;;
    --natural-text)
      natural_text=1
      shift
      ;;
    --print-config)
      print_only=1
      shift
      ;;
    --diagnostic-override)
      (( $# >= 2 )) || die "--diagnostic-override requires NAME=VALUE"
      diagnostic_overrides+=("$2")
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument '$1'"
      ;;
  esac
done

[[ -n "$length" ]] || die "--length is required"
require_positive_int "--length" "$length"
require_positive_int "--n-warm" "$n_warm"
require_positive_int "--n-meas" "$n_meas"
(( length <= MAX_SUPPORTED_LENGTH )) || \
  die "length $length is unsupported; validated production range is 1..$MAX_SUPPORTED_LENGTH"

# A production invocation starts from one source of truth. Clearing every GLM
# and EXL3 variable is intentionally broader than a denylist: newly added
# experiments cannot silently leak in from a user's login shell.
while IFS='=' read -r name _; do
  case "$name" in
    GLM_*|EXL3_*) unset "$name" ;;
  esac
done < <(env)

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_MASK"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$ROOT_DIR"

export GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2
export GLM_MLA_MODE=latent
export GLM_MLA_CACHE_QUANT_BACKEND=q8
export GLM_MLA_B12X_LATENT=1
export GLM_MLA_B12X_EXTEND=1
export GLM_DSA_SPARSE=1
export GLM_MLA_ABSORBED=0
export GLM_B12X_DECODE_GRAPH=1
export GLM_IDX_DECODE_GRAPH=1
export GLM_IDX_SCORE_KERNEL=0
export GLM_IDX_SCORE_GRAPH=0
export GLM_IDX_TOPK_KERNEL=0
export GLM_DSA_GATHER=1
export GLM_DSA_GATHER_MIN_CTX=32768
export GLM_DSA_GATHER_BOUNDS_CHECK=1
export GLM_MLA_DECODE_EINSUM_FP16=1
export GLM_MLA_DECODE_BMM=1
export GLM_DSA_PREFILL_GATHER=1
export GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=0
export GLM_DECODE_SEGMENT_STATE_COALESCED=1
export GLM_SEG_ASYNC_STAGE=1
export EXL3_GEMV_BSZ1=1
export EXL3_INT8_GEMV=1
export GLM_IDX_RECONSTRUCT=
export GLM_F9_NONSM120_TF32=1

reserve="0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25"
placement="$ROOT_DIR/GLM/glm5_2_placement_8gpu_3p1_q8_256k_fast.yaml"
layer_split="25/23/7/5/5/5/5/3+epilog_cuda0"
max_chunk=2048
contiguous_cache=0
decode_policy="dense_cache_only_below_32768"

if (( length < 32768 )); then
  profile="short_fast"
  export GLM_DECODE_SEGMENT_GRAPH=0
  export GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1
  export GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC=1
  export GLM_IDX_TOPK_CAPTURE_TORCH=0
  export GLM_PREFILL_PIPELINE=1
  export GLM_PREFILL_PIPELINE_GRAPH=0
  export GLM_PREFILL_PIPELINE_SYNC_SEGMENT=1
  export GLM_IDX_PREFILL_QUERY_TILE=512
  export GLM_IDX_PREFILL_KEY_TILE=8192
  export GLM_MLA_LATENT_QSUB=16
elif (( length < 65536 )); then
  profile="sparse_32k_fast"
  decode_policy="sparse_gather_fresh_indexer"
  export GLM_DECODE_SEGMENT_GRAPH=0
  export GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1
  export GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC=1
  export GLM_IDX_TOPK_CAPTURE_TORCH=0
  export GLM_PREFILL_PIPELINE=1
  export GLM_PREFILL_PIPELINE_GRAPH=0
  export GLM_PREFILL_PIPELINE_SYNC_SEGMENT=1
  export GLM_IDX_PREFILL_QUERY_TILE=512
  export GLM_IDX_PREFILL_KEY_TILE=8192
  export GLM_MLA_LATENT_QSUB=16
elif (( length == 65536 )); then
  profile="sparse_graph_exact_64k"
  decode_policy="sparse_gather_fresh_indexer"
  export GLM_DECODE_SEGMENT_GRAPH=1
  export GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1
  export GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC=1
  export GLM_IDX_TOPK_CAPTURE_TORCH=1
  export GLM_PREFILL_PIPELINE=1
  export GLM_PREFILL_PIPELINE_GRAPH=0
  export GLM_PREFILL_PIPELINE_SYNC_SEGMENT=1
  export GLM_IDX_PREFILL_QUERY_TILE=512
  export GLM_IDX_PREFILL_KEY_TILE=8192
  export GLM_MLA_LATENT_QSUB=16
else
  profile="q8_256k_fast"
  decode_policy="sparse_gather_fresh_indexer"
  max_chunk=1024
  export GLM_DECODE_SEGMENT_GRAPH=1
  export GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1
  export GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC=1
  export GLM_IDX_TOPK_CAPTURE_TORCH=1
  export GLM_PREFILL_PIPELINE=1
  export GLM_PREFILL_PIPELINE_GRAPH=0
  export GLM_PREFILL_PIPELINE_SYNC_SEGMENT=1
  export GLM_IDX_PREFILL_QUERY_TILE=256
  export GLM_IDX_PREFILL_KEY_TILE=4096
  export GLM_MLA_LATENT_QSUB=8
fi

mode="production"
for override in "${diagnostic_overrides[@]}"; do
  [[ "$override" == *=* ]] || die "diagnostic override must be NAME=VALUE (got '$override')"
  name="${override%%=*}"
  [[ "$name" =~ ^(GLM|EXL3)_[A-Z0-9_]+$ ]] || \
    die "diagnostic override name must start with GLM_ or EXL3_ (got '$name')"
  export "$override"
  mode="DIAGNOSTIC_UNVALIDATED"
done

required_tokens=$(( length + n_warm + n_meas ))
(( required_tokens <= PRODUCTION_CACHE_CAPACITY )) || \
  die "request requires $required_tokens cache slots; production capacity is $PRODUCTION_CACHE_CAPACITY"
cache_capacity=$PRODUCTION_CACHE_CAPACITY

print_config() {
  printf '%s\n' \
    "mode=$mode" \
    "profile=$profile" \
    "requested_length=$length" \
    "cache_capacity=$cache_capacity" \
    "cache_quant=Q8" \
    "cache_backend=$GLM_MLA_CACHE_QUANT_BACKEND" \
    "model=$MODEL" \
    "cuda_visible_devices=$CUDA_VISIBLE_DEVICES" \
    "logical_gpu_map=$GPU_MAP" \
    "placement=$placement" \
    "layer_split=$layer_split" \
    "reserve=$reserve" \
    "attention_mode=latent_sparse_prefill" \
    "decode_policy=$decode_policy" \
    "outer_graph=$GLM_DECODE_SEGMENT_GRAPH" \
    "coalesced_graph_state=$GLM_DECODE_SEGMENT_STATE_COALESCED" \
    "async_segment_stage=$GLM_SEG_ASYNC_STAGE" \
    "prefill_pipeline=$GLM_PREFILL_PIPELINE" \
    "prefill_pipeline_graph=$GLM_PREFILL_PIPELINE_GRAPH" \
    "prefill_query_tile=$GLM_IDX_PREFILL_QUERY_TILE" \
    "prefill_key_tile=$GLM_IDX_PREFILL_KEY_TILE" \
    "latent_qsub=$GLM_MLA_LATENT_QSUB" \
    "max_chunk=$max_chunk" \
    "contiguous_cache=$contiguous_cache" \
    "n_warm=$n_warm" \
    "n_meas=$n_meas" \
    "natural_text=$natural_text" \
    "cleared_inherited_glm_exl3=1"
  env | LC_ALL=C sort | sed -n -e 's/^GLM_/env.GLM_/p' -e 's/^EXL3_/env.EXL3_/p'
}

print_config
if (( print_only )); then
  exit 0
fi

if [[ "$mode" != "production" ]]; then
  printf 'WARNING: diagnostic overrides are active; this is not a production result.\n' >&2
fi

args=(
  -m "$MODEL"
  --lengths "$length"
  --cache_size "$cache_capacity"
  --n_warm "$n_warm"
  --n_meas "$n_meas"
  --max_chunk "$max_chunk"
  --reserve "$reserve"
  --placement_yaml "$placement"
  --tensor_p
  --sparse_only
  --cache_quant 8,8
)
if (( contiguous_cache )); then
  args+=(--single_seq_contig_latent_cache)
fi
if (( natural_text )); then
  args+=(--natural_text)
fi

cd "$ROOT_DIR"
exec /home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/bench_step3_decode_vs_ctx.py "${args[@]}"
