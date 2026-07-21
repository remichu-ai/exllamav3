#include <cuda_fp16.h>
#include "glm_idx.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"
#include "reduction.cuh"

__global__ void glm_decode_state_set_kernel
(
    int32_t* __restrict__ T_dev,
    int64_t* __restrict__ cs_dev,
    int32_t* __restrict__ active_dev,
    int T,
    int topk
)
{
    if (threadIdx.x == 0)
    {
        T_dev[0] = T;
        cs_dev[0] = (int64_t)T - 1;
        active_dev[0] = min(T, topk);
    }
}

void glm_decode_state_set
(
    at::Tensor& T_dev,
    at::Tensor& cs_dev,
    at::Tensor& active_dev,
    int T,
    int topk
)
{
    const at::cuda::OptionalCUDAGuard device_guard(T_dev.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(T_dev, kInt);
    TORCH_CHECK_DTYPE(cs_dev, kLong);
    TORCH_CHECK_DTYPE(active_dev, kInt);
    TORCH_CHECK(T_dev.numel() == 1, "T_dev must contain one element");
    TORCH_CHECK(cs_dev.numel() == 1, "cs_dev must contain one element");
    TORCH_CHECK(active_dev.numel() == 1, "active_dev must contain one element");
    TORCH_CHECK(T_dev.device() == cs_dev.device() && T_dev.device() == active_dev.device(),
                "decode state tensors must be on the same device");
    TORCH_CHECK(T > 0, "T must be positive");
    TORCH_CHECK(topk > 0, "topk must be positive");

    glm_decode_state_set_kernel<<<1, 1, 0, stream>>>
    (
        (int32_t*) T_dev.data_ptr(),
        (int64_t*) cs_dev.data_ptr(),
        (int32_t*) active_dev.data_ptr(),
        T,
        topk
    );
    cuda_check(cudaPeekAtLastError());
}

__global__ void glm_decode_state_set_many_kernel
(
    int32_t* __restrict__ T_all,
    int64_t* __restrict__ cs_all,
    int32_t* __restrict__ active_all,
    const int32_t* __restrict__ topk_all,
    int T,
    int n
)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        T_all[i] = T;
        cs_all[i] = (int64_t)T - 1;
        active_all[i] = min(T, topk_all[i]);
    }
}

void glm_decode_state_set_many
(
    at::Tensor& T_all,
    at::Tensor& cs_all,
    at::Tensor& active_all,
    const at::Tensor& topk_all,
    int T
)
{
    const at::cuda::OptionalCUDAGuard device_guard(T_all.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(T_all, kInt);
    TORCH_CHECK_DTYPE(cs_all, kLong);
    TORCH_CHECK_DTYPE(active_all, kInt);
    TORCH_CHECK_DTYPE(topk_all, kInt);
    TORCH_CHECK(T_all.dim() == 1 && cs_all.dim() == 1 &&
                active_all.dim() == 1 && topk_all.dim() == 1,
                "decode state arrays must be one-dimensional");
    int64_t n = T_all.numel();
    TORCH_CHECK(n > 0, "decode state arrays must not be empty");
    TORCH_CHECK(cs_all.numel() == n && active_all.numel() == n && topk_all.numel() == n,
                "decode state arrays must have matching lengths");
    TORCH_CHECK(T_all.is_contiguous() && cs_all.is_contiguous() &&
                active_all.is_contiguous() && topk_all.is_contiguous(),
                "decode state arrays must be contiguous");
    TORCH_CHECK(T_all.device() == cs_all.device() &&
                T_all.device() == active_all.device() &&
                T_all.device() == topk_all.device(),
                "decode state arrays must be on the same device");
    TORCH_CHECK(T > 0, "T must be positive");

    constexpr int threads = 256;
    int blocks = ((int)n + threads - 1) / threads;
    glm_decode_state_set_many_kernel<<<blocks, threads, 0, stream>>>
    (
        (int32_t*) T_all.data_ptr(),
        (int64_t*) cs_all.data_ptr(),
        (int32_t*) active_all.data_ptr(),
        (const int32_t*) topk_all.data_ptr(),
        T,
        (int)n
    );
    cuda_check(cudaPeekAtLastError());
}

// One block per cache slot t (= blockIdx.x, fixed grid = max_tokens -> graphable).
// blockDim.x = nH * 32 : one warp (32 lanes) per head h = threadIdx.x / 32.
// Each lane handles hd/32 consecutive d-elements of that head's dot product.
// Warp 0 then folds the per-head relu'd, weighted scores into index_scores[t].
//
// T is read from a device pointer (T_dev) so the launch params are constant
// while the valid length varies per replay (CUDA-graph safe).

__global__ void glm_idx_score_kernel
(
    const float* __restrict__ q,      // [nH, hd]
    const float* __restrict__ kc,     // [max_tokens, hd]
    const half* __restrict__ wp,      // [nH]
    const int32_t* __restrict__ T_dev, // device pointer -> current length
    float* __restrict__ out,           // [max_tokens]
    int nH,
    int hd,
    float scale,
    float inv_sqrt_nH
)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int T = *T_dev;

    if (t >= T)
    {
        if (tid == 0) out[t] = -INFINITY;
        return;
    }

    int lane = tid & 31;
    int h = tid >> 5;             // warp index == head index (nH warps)
    int per_lane = hd >> 5;       // hd / 32

    // Per-head dot product (FP32). Lanes outside [nH) contribute nothing.
    float dot = 0.0f;
    if (h < nH)
    {
        const float* qrow = q + h * hd;
        const float* krow = kc + (size_t)t * hd;
        int base = lane * per_lane;
        #pragma unroll
        for (int e = 0; e < per_lane; e++)
            dot += qrow[base + e] * krow[base + e];
        dot = warp_reduce_sum_f(dot);   // lane 0 of warp h now holds dot_h(t)
    }

    // Stage the nH head dots into shared (one per warp).
    __shared__ float hdot[/*nH*/ 32];
    if (h < nH && lane == 0) hdot[h] = dot;
    __syncthreads();

    // Warp 0 folds the weighted relu'd scores: index_scores[t] = sum_h w_h*relu(dot*scale).
    if (tid < 32)
    {
        float acc = 0.0f;
        if (tid < nH)
        {
            float w = __half2float(wp[tid]) * inv_sqrt_nH;
            float s = hdot[tid] * scale;
            s = s > 0.0f ? s : 0.0f;          // relu(dot * scale)
            acc = w * s;
        }
        acc = warp_reduce_sum_f(acc);
        if (tid == 0) out[t] = acc;
    }
}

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
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(q, kFloat);
    TORCH_CHECK_DTYPE(kc, kFloat);
    TORCH_CHECK_DTYPE(wp, kHalf);
    TORCH_CHECK_DTYPE(T_dev, kInt);
    TORCH_CHECK_DTYPE(out, kFloat);
    TORCH_CHECK(hd % 32 == 0, "hd must be a multiple of 32");
    TORCH_CHECK(nH > 0 && nH <= 32, "nH must be in (0, 32]");

    int max_tokens = kc.size(0);
    int threads = nH * 32;
    int blocks = max_tokens;

    glm_idx_score_kernel<<<blocks, threads, 0, stream>>>
    (
        (const float*) q.data_ptr(),
        (const float*) kc.data_ptr(),
        (const half*) wp.data_ptr(),
        (const int32_t*) T_dev.data_ptr(),
        (float*) out.data_ptr(),
        nH, hd, scale, inv_sqrt_nH
    );
    cuda_check(cudaPeekAtLastError());
}

// Target-verify scorer for the production GLM indexer shape. A warp covers 32
// consecutive cache rows, one row per lane. Each lane loads its K row once and
// computes every query/head dot product while K is resident in registers.
// Query vectors and head weights are staged once per CTA. At S=4 this removes
// the legacy scorer's 4 queries * 32 heads = 128 reads of each K row.
template <int ROWS>
__global__ void __launch_bounds__(256, 1) glm_idx_fused_score_rows_kernel
(
    const float* __restrict__ q,           // [ROWS, 32, 128]
    const float* __restrict__ kc,          // [T, 128]
    const half* __restrict__ wp,           // [ROWS, 32]
    const int32_t* __restrict__ positions, // [ROWS]
    float* __restrict__ out,               // [ROWS, T]
    int T
)
{
    constexpr int HEADS = 32;
    constexpr int HEAD_DIM = 128;
    constexpr int Q_PER_ROW = HEADS * HEAD_DIM;
    constexpr float SCALE = 0.08838834764831845f;
    constexpr float INV_SQRT_HEADS = 0.1767766952966369f;

    extern __shared__ float smem[];
    float* q_s = smem;
    float* w_s = q_s + ROWS * Q_PER_ROW;
    for (int i = threadIdx.x; i < ROWS * Q_PER_ROW; i += blockDim.x)
        q_s[i] = q[i];
    for (int i = threadIdx.x; i < ROWS * HEADS; i += blockDim.x)
        w_s[i] = __half2float(wp[i]) * INV_SQRT_HEADS;
    __syncthreads();

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int tile0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 32;
    int stride = gridDim.x * (blockDim.x >> 5) * 32;
    for (int base = tile0; base < T; base += stride)
    {
        int t = base + lane;
        if (t >= T) continue;

        float acc[ROWS][HEADS];
        #pragma unroll
        for (int r = 0; r < ROWS; r++)
            #pragma unroll
            for (int h = 0; h < HEADS; h++)
                acc[r][h] = 0.0f;

        const float4* krow = reinterpret_cast<const float4*>(
            kc + static_cast<size_t>(t) * HEAD_DIM);
        #pragma unroll
        for (int c = 0; c < HEAD_DIM / 8; c++)
        {
            float4 ka = krow[c * 2];
            float4 kb = krow[c * 2 + 1];
            #pragma unroll
            for (int r = 0; r < ROWS; r++)
            {
                const float* qc = q_s + r * Q_PER_ROW + c * 8;
                #pragma unroll
                for (int h = 0; h < HEADS; h++)
                {
                    const float* qh = qc + h * HEAD_DIM;
                    float a = acc[r][h];
                    a = fmaf(qh[0], ka.x, a);
                    a = fmaf(qh[1], ka.y, a);
                    a = fmaf(qh[2], ka.z, a);
                    a = fmaf(qh[3], ka.w, a);
                    a = fmaf(qh[4], kb.x, a);
                    a = fmaf(qh[5], kb.y, a);
                    a = fmaf(qh[6], kb.z, a);
                    a = fmaf(qh[7], kb.w, a);
                    acc[r][h] = a;
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < ROWS; r++)
        {
            float score = 0.0f;
            #pragma unroll
            for (int h = 0; h < HEADS; h++)
            {
                float dot = acc[r][h] * SCALE;
                score = fmaf(
                    w_s[r * HEADS + h], dot > 0.0f ? dot : 0.0f, score
                );
            }
            out[static_cast<size_t>(r) * T + t] =
                t <= positions[r] ? score : -INFINITY;
        }
    }
}

void glm_idx_fused_score_rows
(
    const at::Tensor& q,
    const at::Tensor& kc,
    const at::Tensor& wp,
    const at::Tensor& positions,
    at::Tensor& out
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(q, kFloat);
    TORCH_CHECK_DTYPE(kc, kFloat);
    TORCH_CHECK_DTYPE(wp, kHalf);
    TORCH_CHECK_DTYPE(positions, kInt);
    TORCH_CHECK_DTYPE(out, kFloat);
    TORCH_CHECK(q.is_cuda() && kc.is_cuda() && wp.is_cuda() &&
                positions.is_cuda() && out.is_cuda(),
                "all tensors must be CUDA tensors");
    TORCH_CHECK(q.is_contiguous() && kc.is_contiguous() && wp.is_contiguous() &&
                positions.is_contiguous() && out.is_contiguous(),
                "all tensors must be contiguous");
    TORCH_CHECK(q.device() == kc.device() && q.device() == wp.device() &&
                q.device() == positions.device() && q.device() == out.device(),
                "all tensors must be on the same device");
    TORCH_CHECK(q.dim() == 3 && q.size(1) == 32 && q.size(2) == 128,
                "q must have shape [s, 32, 128]");
    TORCH_CHECK(kc.dim() == 2 && kc.size(1) == 128,
                "kc must have shape [T, 128]");
    int rows = q.size(0);
    int T = kc.size(0);
    TORCH_CHECK(rows >= 2 && rows <= 5, "s must be in [2, 5]");
    TORCH_CHECK(T > 0, "T must be positive");
    TORCH_CHECK(wp.numel() == rows * 32, "wp must have shape [s, 32]");
    TORCH_CHECK(positions.numel() == rows, "positions must contain s elements");
    TORCH_CHECK(out.dim() == 2 && out.size(0) == rows && out.size(1) == T,
                "out must have shape [s, T]");

    constexpr int threads = 256;
    int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    int blocks = num_sms * (rows == 2 ? 2 : 1);
    size_t smem = static_cast<size_t>(rows) * (32 * 128 + 32) * sizeof(float);

#define LAUNCH_GLM_IDX_ROWS(ROWS)                                              \
    do                                                                         \
    {                                                                          \
        auto kernel = &glm_idx_fused_score_rows_kernel<ROWS>;                  \
        cuda_check(cudaFuncSetAttribute(                                       \
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));  \
        kernel<<<blocks, threads, smem, stream>>>(                              \
            (const float*)q.data_ptr(),                                         \
            (const float*)kc.data_ptr(),                                        \
            (const half*)wp.data_ptr(),                                         \
            (const int32_t*)positions.data_ptr(),                               \
            (float*)out.data_ptr(), T);                                         \
    } while (0)

    switch (rows)
    {
        case 2: LAUNCH_GLM_IDX_ROWS(2); break;
        case 3: LAUNCH_GLM_IDX_ROWS(3); break;
        case 4: LAUNCH_GLM_IDX_ROWS(4); break;
        case 5: LAUNCH_GLM_IDX_ROWS(5); break;
    }
#undef LAUNCH_GLM_IDX_ROWS
    cuda_check(cudaPeekAtLastError());
}

// ---- Prefill indexer score (s query tokens) -------------------------------
// Generalizes glm_idx_score_kernel (decode, s==1) to s query tokens with a
// per-query causal mask and per-query head weights. It is the prefill analogue
// of GLM_IDX_SCORE_KERNEL: it replaces the torch
//   scores  = relu(einsum("shd,td->sht", q, kc) * scale)         // [s, nH, T]
//   index   = einsum("sh,sht->st", wp*inv_sqrt_nH, scores)       // [s, T]
//   index   = masked_fill(key_pos > positions[i], -inf)          // causal
// with one fused launch that writes only [s, T] (no [s, nH, T] materialization
// -> the OOM risk at long context is gone). topk then runs EAGERLY per row.
//
// Grid  = (ceil(T / TILE_T), s); blockIdx.x = t-tile, blockIdx.y = query i.
// Block = (nH * 32) threads; warp h (tid>>5) owns head h; lane (tid&31) owns
//         hd/32 consecutive d-elements. Each block loads query i's q row once
//         into per-lane registers and loops over TILE_T consecutive cache
//         slots, amortizing the block setup (the naive (T, s) grid would spawn
//         up to 16M tiny, latency-bound blocks at 32k x 512).
//
// For each (i, t) with t <= positions[i]:
//   index_scores[i, t] = sum_h (wp[i,h]*inv_sqrt_nH) * relu((q[i,h].kc[t])*scale)
// For t > positions[i] (non-causal): -inf.
//
// Bit-stability: each (i, t) is scored independently (no cuBLAS, no padding),
// so the [0,T) results are identical for any T -> the selection is stable.
// The only diff vs the torch einsum is FP32 reduction order (a few ulp).

constexpr int GLM_IDX_PREFILL_TILE = 32;

__global__ void glm_idx_prefill_score_kernel
(
    const float* __restrict__ q,            // [s, nH, hd]
    const float* __restrict__ kc,           // [T, hd]   (T = current cache length)
    const half* __restrict__ wp,            // [s, nH]
    const int32_t* __restrict__ positions,  // [s]  absolute position of each query
    float* __restrict__ out,                // [s, T]
    int T,
    int nH,
    int hd,
    float scale,
    float inv_sqrt_nH
)
{
    int i    = blockIdx.y;
    int tile = blockIdx.x;
    int tid  = threadIdx.x;
    int lane = tid & 31;
    int h    = tid >> 5;             // warp index == head index (nH warps)
    int per_lane = hd >> 5;          // hd / 32
    int pos_i = positions[i];        // block-uniform: query i's absolute position

    // Load this lane's slice of q[i, h, :] once (per_lane floats). Lanes with
    // h >= nH contribute nothing (nH <= 32).
    const int QREG_MAX = 8;          // supports hd up to 256 (GLM indexer hd=128)
    float qreg[QREG_MAX];
    if (h < nH)
    {
        const float* qrow = q + (size_t)i * nH * hd + (size_t)h * hd;
        int base = lane * per_lane;
        for (int e = 0; e < per_lane; e++) qreg[e] = qrow[base + e];
    }

    __shared__ float hdot[/*nH*/ 32];

    int t0 = tile * GLM_IDX_PREFILL_TILE;
    for (int tt = 0; tt < GLM_IDX_PREFILL_TILE; tt++)
    {
        int t = t0 + tt;
        if (t >= T) break;          // block-uniform: all threads exit together

        if (t > pos_i)
        {
            // Non-causal slot -> -inf (matches torch masked_fill). Block-uniform.
            if (tid == 0) out[(size_t)i * T + t] = -INFINITY;
            continue;
        }

        // Per-head dot product over this lane's d-slice (FP32).
        float dot = 0.0f;
        if (h < nH)
        {
            const float* krow = kc + (size_t)t * hd;
            int base = lane * per_lane;
            for (int e = 0; e < per_lane; e++) dot += qreg[e] * krow[base + e];
            dot = warp_reduce_sum_f(dot);   // lane 0 of warp h holds dot_h(t)
        }

        // Stage the nH head dots into shared (one per warp).
        if (h < nH && lane == 0) hdot[h] = dot;
        __syncthreads();

        // Warp 0 folds the weighted relu'd scores.
        if (tid < 32)
        {
            float acc = 0.0f;
            if (tid < nH)
            {
                float w = __half2float(wp[(size_t)i * nH + tid]) * inv_sqrt_nH;
                float s = hdot[tid] * scale;
                s = s > 0.0f ? s : 0.0f;        // relu(dot * scale)
                acc = w * s;
            }
            acc = warp_reduce_sum_f(acc);
            if (tid == 0) out[(size_t)i * T + t] = acc;
        }
        __syncthreads();   // guard hdot reuse next iteration
    }
}

void glm_idx_prefill_score
(
    const at::Tensor& q,            // [s, nH, hd] float
    const at::Tensor& kc,           // [T, hd] float
    const at::Tensor& wp,           // [s, nN] half
    const at::Tensor& positions,    // [s] int32 (absolute position per query)
    at::Tensor& out,                // [s, T] float
    int nH,
    int hd,
    float scale,
    float inv_sqrt_nH
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(q, kFloat);
    TORCH_CHECK_DTYPE(kc, kFloat);
    TORCH_CHECK_DTYPE(wp, kHalf);
    TORCH_CHECK_DTYPE(positions, kInt);
    TORCH_CHECK_DTYPE(out, kFloat);
    TORCH_CHECK(hd % 32 == 0, "hd must be a multiple of 32");
    TORCH_CHECK(nH > 0 && nH <= 32, "nH must be in (0, 32]");

    int s = q.size(0);
    int T = kc.size(0);
    int tiles = (T + GLM_IDX_PREFILL_TILE - 1) / GLM_IDX_PREFILL_TILE;
    int threads = nH * 32;
    dim3 grid(tiles, s);

    glm_idx_prefill_score_kernel<<<grid, threads, 0, stream>>>
    (
        (const float*) q.data_ptr(),
        (const float*) kc.data_ptr(),
        (const half*) wp.data_ptr(),
        (const int32_t*) positions.data_ptr(),
        (float*) out.data_ptr(),
        T, nH, hd, scale, inv_sqrt_nH
    );
    cuda_check(cudaPeekAtLastError());
}

// ---- Graph-safe row-wise top-k for DSA index scores -----------------------
// This is a compact radix-select implementation for the GLM sparse verifier
// path. It deliberately returns an unordered selected set: downstream sparse
// attention masks/gathers by membership, and avoiding a final sort keeps the
// kernel simple. Scores are float32; -inf naturally maps below finite scores.

__device__ inline uint32_t glm_idx_float_key(float x)
{
    if (isnan(x)) return 0u;
    uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ inline int glm_idx_warp_sum_i(int v)
{
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

__device__ inline int glm_idx_block_sum_i(int v)
{
    __shared__ int shared[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = glm_idx_warp_sum_i(v);
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    int num_warps = (blockDim.x + 31) >> 5;
    v = (warp == 0 && lane < num_warps) ? shared[lane] : 0;
    if (warp == 0) v = glm_idx_warp_sum_i(v);
    return v;
}

__global__ void glm_idx_topk_select_kernel
(
    const float* __restrict__ scores,
    int rows,
    int T,
    int k,
    int32_t* __restrict__ thresholds,
    int32_t* __restrict__ counts
)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= rows) return;

    const float* row_scores = scores + (size_t) row * T;
    __shared__ uint32_t prefix_s;
    __shared__ uint32_t mask_s;
    __shared__ int rank_s;

    if (tid == 0)
    {
        prefix_s = 0u;
        mask_s = 0u;
        rank_s = k;
    }
    __syncthreads();

    for (int bit = 31; bit >= 0; --bit)
    {
        uint32_t bit_mask = 1u << bit;
        uint32_t prefix = prefix_s;
        uint32_t mask = mask_s;
        int local = 0;
        for (int t = tid; t < T; t += blockDim.x)
        {
            uint32_t key = glm_idx_float_key(row_scores[t]);
            if ((key & mask) == prefix && (key & bit_mask)) local++;
        }
        int count = glm_idx_block_sum_i(local);
        if (tid == 0)
        {
            if (count >= rank_s)
            {
                prefix_s |= bit_mask;
            }
            else
            {
                rank_s -= count;
            }
            mask_s |= bit_mask;
        }
        __syncthreads();
    }

    if (tid == 0)
    {
        thresholds[row] = (int32_t) prefix_s;
        counts[row] = 0;
    }
}

__global__ void glm_idx_topk_fill_kernel
(
    const float* __restrict__ scores,
    int32_t* __restrict__ out,
    const int32_t* __restrict__ thresholds,
    int32_t* __restrict__ counts,
    int rows,
    int T,
    int k,
    bool equal_pass
)
{
    int row = blockIdx.y;
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || t >= T) return;

    uint32_t threshold = (uint32_t) thresholds[row];
    uint32_t key = glm_idx_float_key(scores[(size_t) row * T + t]);
    bool take = equal_pass ? (key == threshold) : (key > threshold);
    if (!take) return;

    int pos = atomicAdd(counts + row, 1);
    if (pos < k) out[(size_t) row * k + pos] = t;
}

void glm_idx_topk
(
    const at::Tensor& scores,
    at::Tensor& out,
    at::Tensor& thresholds,
    at::Tensor& counts,
    int k
)
{
    const at::cuda::OptionalCUDAGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(scores, kFloat);
    TORCH_CHECK_DTYPE(out, kInt);
    TORCH_CHECK_DTYPE(thresholds, kInt);
    TORCH_CHECK_DTYPE(counts, kInt);
    TORCH_CHECK_DIM(scores, 2);
    TORCH_CHECK_DIM(out, 2);
    TORCH_CHECK_DIM(thresholds, 1);
    TORCH_CHECK_DIM(counts, 1);
    TORCH_CHECK(scores.is_contiguous(), "scores must be contiguous");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
    TORCH_CHECK(thresholds.is_contiguous(), "thresholds must be contiguous");
    TORCH_CHECK(counts.is_contiguous(), "counts must be contiguous");
    TORCH_CHECK(scores.is_cuda() && out.is_cuda() && thresholds.is_cuda() && counts.is_cuda(),
                "all tensors must be CUDA tensors");

    int rows = scores.size(0);
    int T = scores.size(1);
    TORCH_CHECK(k > 0 && k <= T, "k must be in (0, T]");
    TORCH_CHECK_SIZE(out, 0, rows);
    TORCH_CHECK_SIZE(out, 1, k);
    TORCH_CHECK_SIZE(thresholds, 0, rows);
    TORCH_CHECK_SIZE(counts, 0, rows);

    constexpr int threads = 256;
    glm_idx_topk_select_kernel<<<rows, threads, 0, stream>>>
    (
        (const float*) scores.data_ptr(),
        rows,
        T,
        k,
        (int32_t*) thresholds.data_ptr(),
        (int32_t*) counts.data_ptr()
    );
    cuda_check(cudaPeekAtLastError());

    dim3 grid(CEIL_DIVIDE(T, threads), rows);
    glm_idx_topk_fill_kernel<<<grid, threads, 0, stream>>>
    (
        (const float*) scores.data_ptr(),
        (int32_t*) out.data_ptr(),
        (const int32_t*) thresholds.data_ptr(),
        (int32_t*) counts.data_ptr(),
        rows,
        T,
        k,
        false
    );
    cuda_check(cudaPeekAtLastError());

    glm_idx_topk_fill_kernel<<<grid, threads, 0, stream>>>
    (
        (const float*) scores.data_ptr(),
        (int32_t*) out.data_ptr(),
        (const int32_t*) thresholds.data_ptr(),
        (int32_t*) counts.data_ptr(),
        rows,
        T,
        k,
        true
    );
    cuda_check(cudaPeekAtLastError());
}
