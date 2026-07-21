#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export IN_DIR="${IN_DIR:-/mnt/nvme2n1/gallama2/models/GLM-5.2-dspark-preview-epoch6}"
export OUT_DIR="${OUT_DIR:-/mnt/nvme2n1/gallama2/models/GLM-5.2-DSpark-preview-epoch6-exl3-8bit-mul1-markov-bf16}"
export WORK_DIR="${WORK_DIR:-/mnt/nvme2n1/gallama2/work/GLM-5.2-DSpark-preview-epoch6-exl3-8bit-mul1-markov-bf16-work}"
export PROVENANCE_FILE="${PROVENANCE_FILE:-$REPO_DIR/GLM/dspark_preview_source_artifact_2026-07-13.json}"
export LOG_FILE="${LOG_FILE:-/home/remichu/logs/glm52-dspark-preview-epoch6-8bit-markov-bf16-quant.log}"
export EXPECTED_MODEL_SHA256="${EXPECTED_MODEL_SHA256:-bc3a11bf983a9ae73a9fd69a4b899551942bb70db5bbe2e4204c71918d747fbf}"
export EXPECTED_REVISION="${EXPECTED_REVISION:-7ff03018b3a443bfb9fca166739bd5f37ee5908b}"

exec "$REPO_DIR/GLM/quantize_glm5_2_dspark_8bit_mul1_markov_bf16.sh" "$@"
