#pragma once

#include <ATen/Tensor.h>

// Fused GLM-5.2 DSA indexer score kernel (decode, s==1).
//
// Computes, for every valid cache position t in [0, T):
//   dot_h(t)   = sum_d q[h,d] * kc[t,d]                         (FP32)
//   score_h(t) = relu(dot_h(t) * scale)
//   index_scores[t] = sum_h (wp[h] * inv_sqrt_nH) * score_h(t)  (FP32)
// and writes -inf for t >= T. This mirrors the HF-faithful eager tail
//   scores  = relu(einsum("shd,td->sht", q, kc) * scale)
//   index   = einsum("sh,sht->st", wp*inv_sqrt_nH, scores)
// but as ONE custom kernel that reads T from a device pointer, so it has a
// fixed grid / fixed pointer set -> CUDA-graphable with NO length bucketing
// (T varies on replay via T_dev, exactly the b12x `active` pattern). Because
// each t is scored independently (no cuBLAS matmul, no width padding), the
// [0,T) results are identical for any buffer width -> no cuBLAS-algo-flip
// topk divergence at long context (the bug that killed the torch-op tail graph).
//
// q  : [1, nH, hd] float  (rotated indexer query, prefix-graph output)
// kc : [max_tokens, hd] float (indexer K-cache buffer, address-stable; rows>=T stale)
// wp : [1, nH] half        (head weights, prefix-graph output)
// T_dev : [1] int32 device (current valid length; read by the kernel)
// out : [max_tokens] float (index_scores; -inf for t>=T)
void glm_idx_score
(
    const at::Tensor& q,
    const at::Tensor& kc,
    const at::Tensor& wp,
    const at::Tensor& T_dev,
    at::Tensor& out,
    int nH,
    int hd,
    float scale,
    float inv_sqrt_nH
);

// Multi-row GLM-5.2 target-verifier scorer. This is the S=2..5 analogue of
// glm_idx_score: one lane owns one cache row, reads that K row once, and
// retains all row/head accumulators in registers. Unlike the legacy prefill
// scorer below, it does not reread each K row once per head and query.
//
// q         : [s, 32, 128] float, s in [2, 5]
// kc        : [T, 128] float
// wp        : [s, 32] half
// positions : [s] int32 causal cutoff per query
// out       : [s, T] float, with -inf above each row's causal cutoff
void glm_idx_fused_score_rows
(
    const at::Tensor& q,
    const at::Tensor& kc,
    const at::Tensor& wp,
    const at::Tensor& positions,
    at::Tensor& out
);

// Fused GLM-5.2 DSA indexer PREFILL score kernel (s query tokens).
// Generalizes glm_idx_score to s queries: computes index_scores [s, T] in one
// launch with a per-query causal mask (positions[i]) and per-query head weights
// wp [s, nH], avoiding the [s, nH, T] torch materialization. Tiled over T
// (GLM_IDX_PREFILL_TILE = 32) to amortize block setup. topk runs EAGERLY by
// the caller (graph-unsafe).
//
// q         : [s, nH, hd] float  (rotated indexer queries)
// kc        : [T, hd] float      (indexer K-cache, current length T)
// wp        : [s, nH] half       (per-query head weights)
// positions : [s] int32          (absolute position of each query; causal cutoff)
// out       : [s, T] float       (index_scores; -inf for t > positions[i])
void glm_idx_prefill_score
(
    const at::Tensor& q,
    const at::Tensor& kc,
    const at::Tensor& wp,
    const at::Tensor& positions,
    at::Tensor& out,
    int nH,
    int hd,
    float scale,
    float inv_sqrt_nH
);

// Graph-capturable row-wise top-k selection for GLM DSA index scores.
// Selects the top k columns from scores [rows, T] into out [rows, k] int32.
// thresholds and counts are caller-owned scratch tensors [rows] int32 so the
// wrapper performs no allocations during CUDA graph capture. The output order
// is unspecified; attention only consumes the selected key set.
void glm_idx_topk
(
    const at::Tensor& scores,
    at::Tensor& out,
    at::Tensor& thresholds,
    at::Tensor& counts,
    int k
);

// Aliasing per-segment decode state update. Kept for the explicit shared-state
// diagnostic mode.
void glm_decode_state_set
(
    at::Tensor& T_dev,
    at::Tensor& cs_dev,
    at::Tensor& active_dev,
    int T,
    int topk
);

// Coalesced update over private per-layer state. Each array element has a
// stable, distinct address captured by one MLA layer in the outer segment
// graph; one eager launch updates the whole segment before replay.
void glm_decode_state_set_many
(
    at::Tensor& T_all,
    at::Tensor& cs_all,
    at::Tensor& active_all,
    const at::Tensor& topk_all,
    int T
);
