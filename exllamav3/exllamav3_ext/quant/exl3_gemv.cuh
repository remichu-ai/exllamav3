#pragma once

#include <ATen/Tensor.h>
#include "../graph.cuh"

void exl3_gemv
(
    const at::Tensor& A,
    const at::Tensor& B,
    at::Tensor& C,
    const c10::optional<at::Tensor>& suh,
    const c10::optional<at::Tensor>& A_had,
    const c10::optional<at::Tensor>& svh,
    bool mcg,
    bool mul1,
    Graph* graph
);

// F2 Track B Phase 3: pointer-list GEMV for routed MoE experts and M=2 dense
// gate/up pairs.
// Replaces exl3_mgemm_gr for the gate/up/down calls in BC_BlockSparseMLP when
// EXL3_GEMV_BSZ1=1. Reads selected expert indices on-device (graph-safe).
//
// - A:        [bszm_in, M, K] (gate/up: bszm_in=1; down: bszm_in=num_slots), half
// - B:        kLong pointer-list tensor of per-expert trellis pointers
// - C:        [bszm_out, M, N] (gate/up: per-matrix rows; down: reduced into row 0)
// - suh:      kLong pointer-list tensor of per-expert input Hadamard scales
// - A_had:    scratch [num_slots, M, K], half
// - svh:      kLong pointer-list tensor of per-expert output Hadamard scales
// - indices:  optional [bszm] int64 device tensor of selected expert ids
// - weights:  optional [bszm] half device tensor of routing weights (down only)
// - K:        bits (used to infer trellis element width: 16*K)
// - mcg/mul1: codebook selectors
// - min/max_index: expert-id filter (-1,-1 = no filter / index directly)
void exl3_gemv_mgemm_gr
(
    const at::Tensor& A,
    const at::Tensor& B,
    at::Tensor& C,
    const at::Tensor& suh,
    const at::Tensor& A_had,
    const at::Tensor& svh,
    const c10::optional<at::Tensor>& indices,
    const c10::optional<at::Tensor>& weights,
    int K,
    bool mcg,
    bool mul1,
    int min_index,
    int max_index,
    Graph* graph
);

void exl3_gemv_mgemm_gr_grouped
(
    const at::Tensor& A,
    const at::Tensor& B,
    at::Tensor& C,
    const at::Tensor& suh,
    const at::Tensor& A_had,
    const at::Tensor& svh,
    const at::Tensor& indices,
    const c10::optional<at::Tensor>& weights,
    int K,
    bool mcg,
    bool mul1,
    int min_index,
    int max_index,
    bool input_per_token,
    int slots_per_token,
    Graph* graph
);
