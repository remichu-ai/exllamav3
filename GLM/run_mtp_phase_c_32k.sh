#!/usr/bin/env bash
set -euo pipefail

# Phase C second rung: front-device split graphs only. Full-indexer layers and
# all RTX 3090 shared-layer runs stay eager; cuda:0-3 shared runs are graphed.

export GLM_MTP_TV_GRAPH=1
export GLM_MTP_TV_GRAPH_SPARSE=1
export GLM_MTP_TV_GRAPH_SPLIT=1
export GLM_MTP_TV_GRAPH_SPLIT_DEVS="0,1,2,3"
export GLM_MTP_TV_TOPK_CAPTURE_TORCH=0
export GLM_IDX_TOPK_CAPTURE_TORCH=0
export GLM_MTP_TV_GRAPH_DEBUG=1
export GLM_DSA_GATHER_BOUNDS_CHECK=1

LENGTHS=32768 \
N_WARM=4 \
N_MEAS="${N_MEAS:-100}" \
MAX_CHUNK=2048 \
GATHER_MIN_CTX=32768 \
NUM_DRAFT_TOKENS=2 \
NATURAL_TEXT=1 \
MTP_TV_GRAPH_AB=1 \
bash GLM/run_3bpw_64k_mtp_d2.sh
