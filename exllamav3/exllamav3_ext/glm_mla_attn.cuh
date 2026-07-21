#pragma once

#include <ATen/Tensor.h>

void glm_mla_attn_decode
(
    const at::Tensor& q,          // [64, 576] fp32
    const at::Tensor& latent,     // [L, 576] fp16, contiguous latent cache [c_kv | k_rope]
    const at::Tensor& out,        // [64, 512] fp32
    int kv_chunk_size,
    float sm_scale
);

void glm_mla_attn_decode_tiled
(
    const at::Tensor& q,          // [64, 576] fp16
    const at::Tensor& latent,     // [L, 576] fp16, contiguous latent cache [c_kv | k_rope]
    const at::Tensor& out,        // [64, 512] fp32
    int kv_chunk_size,
    float sm_scale
);


void glm_mla_attn_decode_llama
(
    const at::Tensor& q,          // [64, 576] fp16
    const at::Tensor& latent,     // [L, 576] fp16, contiguous latent cache [c_kv | k_rope]
    const at::Tensor& out,        // [64, 512] fp32
    int kv_chunk_size,
    float sm_scale
);

void glm_mla_attn_target_verify
(
    const at::Tensor& q,          // [64, S, 576] fp16
    const at::Tensor& latent,     // [S, K, 576] fp16, gathered per-query latent rows
    const at::Tensor& sel,        // [S, K] int32 logical positions for causal masking
    const at::Tensor& out,        // [64, S, 512] fp32
    int64_t cache_start,
    float sm_scale
);

void glm_mla_attn_target_verify_paged
(
    const at::Tensor& q,           // [64, S, 576] fp16
    const at::Tensor& k_cache,     // [pages, 256, 1, 576] fp16 paged latent cache
    const at::Tensor& block_table, // [1, pages] int32 logical -> physical pages
    const at::Tensor& sel,         // [S, K] int32 logical positions for sparse keys
    const at::Tensor& out,         // [64, S, 512] fp32
    int64_t cache_start,
    float sm_scale
);

// Graph-safe variant: cache_start is read from a device tensor ([1] int32)
// instead of a host int64, so the kernel can be captured in a CUDA graph and
// replayed with different cs values without re-capture.
void glm_mla_attn_target_verify_paged_graph
(
    const at::Tensor& q,           // [64, S, 576] fp16
    const at::Tensor& k_cache,     // [pages, 256, 1, 576] fp16 paged latent cache
    const at::Tensor& block_table, // [1, pages] int32 logical -> physical pages
    const at::Tensor& sel,         // [S, K] int32 logical positions for sparse keys
    const at::Tensor& out,         // [64, S, 512] fp32
    const at::Tensor& cs_dev,      // [1] int32 device tensor: cache_start
    float sm_scale
);
