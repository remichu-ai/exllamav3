#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "glm_mla_attn.cuh"
#include "util.h"
#include "util.cuh"
#include "quant/exl3_devctx.cuh"

namespace
{

constexpr int GLM_MLA_HEADS = 64;
constexpr int GLM_MLA_DQK = 576;
constexpr int GLM_MLA_DV = 512;
constexpr int GLM_MLA_GROUP = 16;
constexpr int GLM_MLA_HEAD_GROUPS = GLM_MLA_HEADS / GLM_MLA_GROUP;
constexpr int GLM_MLA_THREADS = GLM_MLA_DQK / 2;
constexpr int GLM_MLA_WARPS = GLM_MLA_THREADS / 32;
constexpr int GLM_MLA_TILED_THREADS = 256;
constexpr int GLM_MLA_TILED_WARPS = GLM_MLA_TILED_THREADS / 32;
constexpr int GLM_MLA_TILED_KV_SUB = 64;
constexpr int GLM_MLA_LLAMA_THREADS = 64;
constexpr int GLM_MLA_LLAMA_WARPS = GLM_MLA_LLAMA_THREADS / 32;
constexpr int GLM_MLA_LLAMA_KV_SUB = 32;
constexpr int GLM_MLA_PAGE_SIZE = 256;

template<int G>
__global__ void glm_mla_attn_chunked_decode_kernel
(
    const float* __restrict__ q,       // [64, 576]
    const half*  __restrict__ latent,  // [L, 576], V is latent[:, :512]
    float*       __restrict__ ws,      // [64, n_chunks, 514]
    int64_t L,
    int64_t n_chunks,
    int64_t kv_chunk_size,
    float scale
)
{
    const int head_group = (int) blockIdx.x;
    const int64_t chunk = (int64_t) blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int d0 = tid * 2;
    const int d1 = d0 + 1;
    const int head_start = head_group * G;

    __shared__ float partial_smem[G * GLM_MLA_WARPS];
    __shared__ float score_smem[G];

    float q0[G];
    float q1[G];
    #pragma unroll
    for (int g = 0; g < G; ++g)
    {
        const int h = head_start + g;
        q0[g] = q[h * GLM_MLA_DQK + d0];
        q1[g] = q[h * GLM_MLA_DQK + d1];
    }

    float m_reg[G];
    float l_reg[G];
    float o0_reg[G];
    float o1_reg[G];
    #pragma unroll
    for (int g = 0; g < G; ++g)
    {
        m_reg[g] = -INFINITY;
        l_reg[g] = 0.0f;
        o0_reg[g] = 0.0f;
        o1_reg[g] = 0.0f;
    }

    const int64_t kv_start = chunk * kv_chunk_size;
    const int64_t kv_end = min(kv_start + kv_chunk_size, L);

    for (int64_t kv_pos = kv_start; kv_pos < kv_end; ++kv_pos)
    {
        const uint64_t k_off = (uint64_t) kv_pos * (uint64_t) GLM_MLA_DQK + (uint64_t) d0;
        const half2 k_reg = *((const half2*) (latent + k_off));
        const float2 kf = __half22float2(k_reg);

        float partial[G];
        #pragma unroll
        for (int g = 0; g < G; ++g)
            partial[g] = q0[g] * kf.x + q1[g] * kf.y;

        #pragma unroll
        for (int g = 0; g < G; ++g)
        {
            for (int mask = 16; mask > 0; mask >>= 1)
                partial[g] += __shfl_xor_sync(0xffffffff, partial[g], mask);
        }

        if (lane_id == 0)
        {
            #pragma unroll
            for (int g = 0; g < G; ++g)
                partial_smem[g * GLM_MLA_WARPS + warp_id] = partial[g];
        }
        __syncthreads();

        if (warp_id == 0 && lane_id < G)
        {
            const int g = lane_id;
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLM_MLA_WARPS; ++w)
                s += partial_smem[g * GLM_MLA_WARPS + w];
            score_smem[g] = s * scale;
        }
        __syncthreads();

        float2 vf;
        if (tid < GLM_MLA_DV / 2)
        {
            const half2 v_reg = *((const half2*) (latent + k_off));
            vf = __half22float2(v_reg);
        }
        else
        {
            vf.x = 0.0f;
            vf.y = 0.0f;
        }

        #pragma unroll
        for (int g = 0; g < G; ++g)
        {
            const float s = score_smem[g];
            const float m_new = fmaxf(m_reg[g], s);
            const float alpha = __expf(m_reg[g] - m_new);
            const float exp_s = __expf(s - m_new);
            if (tid < GLM_MLA_DV / 2)
            {
                o0_reg[g] = alpha * o0_reg[g] + exp_s * vf.x;
                o1_reg[g] = alpha * o1_reg[g] + exp_s * vf.y;
            }
            l_reg[g] = alpha * l_reg[g] + exp_s;
            m_reg[g] = m_new;
        }
    }

    #pragma unroll
    for (int g = 0; g < G; ++g)
    {
        const int h = head_start + g;
        float* out = ws + (((uint64_t) h * (uint64_t) n_chunks + (uint64_t) chunk) * (uint64_t) (GLM_MLA_DV + 2));
        if (tid == 0)
        {
            out[0] = m_reg[g];
            out[1] = l_reg[g];
        }
        if (tid < GLM_MLA_DV / 2)
        {
            out[2 + d0] = o0_reg[g];
            out[2 + d1] = o1_reg[g];
        }
    }
}

__global__ void glm_mla_attn_tiled_decode_kernel
(
    const half*  __restrict__ q,       // [64, 576]
    const half*  __restrict__ latent,  // [L, 576], V is latent[:, :512]
    float*       __restrict__ ws,      // [64, n_chunks, 514]
    int64_t L,
    int64_t n_chunks,
    int64_t kv_chunk_size,
    float scale
)
{
    namespace wmma = nvcuda::wmma;

    const int head_group = (int) blockIdx.x;
    const int64_t chunk = (int64_t) blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int head_start = head_group * GLM_MLA_GROUP;

    __shared__ float score_smem[GLM_MLA_GROUP * GLM_MLA_TILED_KV_SUB];
    __shared__ half prob_smem[GLM_MLA_GROUP * GLM_MLA_TILED_KV_SUB];
    __shared__ float o_smem[GLM_MLA_GROUP * GLM_MLA_DV];
    __shared__ float pv_tile_smem[GLM_MLA_TILED_WARPS * 16 * 16];
    __shared__ float m_smem[GLM_MLA_GROUP];
    __shared__ float l_smem[GLM_MLA_GROUP];
    __shared__ float alpha_smem[GLM_MLA_GROUP];

    for (int i = tid; i < GLM_MLA_GROUP * GLM_MLA_DV; i += GLM_MLA_TILED_THREADS)
        o_smem[i] = 0.0f;
    if (tid < GLM_MLA_GROUP)
    {
        m_smem[tid] = -INFINITY;
        l_smem[tid] = 0.0f;
    }
    __syncthreads();

    const int64_t kv_start = chunk * kv_chunk_size;
    const int64_t kv_end = min(kv_start + kv_chunk_size, L);

    for (int64_t sub_start = kv_start; sub_start < kv_end; sub_start += GLM_MLA_TILED_KV_SUB)
    {
        const int actual = (int) min((int64_t) GLM_MLA_TILED_KV_SUB, kv_end - sub_start);

        if (actual == GLM_MLA_TILED_KV_SUB)
        {
            if (warp_id < GLM_MLA_TILED_KV_SUB / 16)
            {
                const int n0 = warp_id * 16;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_frag;
                wmma::fill_fragment(acc_frag, 0.0f);

                #pragma unroll
                for (int kk = 0; kk < GLM_MLA_DQK; kk += 16)
                {
                    wmma::load_matrix_sync(a_frag, q + head_start * GLM_MLA_DQK + kk, GLM_MLA_DQK);
                    wmma::load_matrix_sync(b_frag, latent + (sub_start + n0) * GLM_MLA_DQK + kk, GLM_MLA_DQK);
                    wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                }
                wmma::store_matrix_sync(score_smem + n0, acc_frag, GLM_MLA_TILED_KV_SUB, wmma::mem_row_major);
            }
        }
        else
        {
            for (int i = tid; i < GLM_MLA_GROUP * GLM_MLA_TILED_KV_SUB; i += GLM_MLA_TILED_THREADS)
                score_smem[i] = -INFINITY;
            __syncthreads();
            for (int i = tid; i < GLM_MLA_GROUP * actual; i += GLM_MLA_TILED_THREADS)
            {
                const int g = i / actual;
                const int n = i - g * actual;
                float s = 0.0f;
                const half* q_ptr = q + (head_start + g) * GLM_MLA_DQK;
                const half* k_ptr = latent + (sub_start + n) * GLM_MLA_DQK;
                #pragma unroll
                for (int kk = 0; kk < GLM_MLA_DQK; kk += 2)
                {
                    const half2 qh = *((const half2*) (q_ptr + kk));
                    const half2 kh = *((const half2*) (k_ptr + kk));
                    const float2 qf = __half22float2(qh);
                    const float2 kf = __half22float2(kh);
                    s += qf.x * kf.x + qf.y * kf.y;
                }
                score_smem[g * GLM_MLA_TILED_KV_SUB + n] = s;
            }
        }
        __syncthreads();

        if (tid < GLM_MLA_GROUP)
        {
            const int g = tid;
            float row_max = -INFINITY;
            #pragma unroll
            for (int n = 0; n < GLM_MLA_TILED_KV_SUB; ++n)
            {
                const float s = n < actual ? score_smem[g * GLM_MLA_TILED_KV_SUB + n] * scale : -INFINITY;
                row_max = fmaxf(row_max, s);
            }

            const float m_old = m_smem[g];
            const float l_old = l_smem[g];
            const float m_new = fmaxf(m_old, row_max);
            const float alpha = __expf(m_old - m_new);
            float l_sub = 0.0f;
            #pragma unroll
            for (int n = 0; n < GLM_MLA_TILED_KV_SUB; ++n)
            {
                float p = 0.0f;
                if (n < actual)
                {
                    p = __expf(score_smem[g * GLM_MLA_TILED_KV_SUB + n] * scale - m_new);
                    l_sub += p;
                }
                score_smem[g * GLM_MLA_TILED_KV_SUB + n] = p;
                prob_smem[g * GLM_MLA_TILED_KV_SUB + n] = __float2half_rn(p);
            }
            alpha_smem[g] = alpha;
            m_smem[g] = m_new;
            l_smem[g] = alpha * l_old + l_sub;
        }
        __syncthreads();

        if (actual == GLM_MLA_TILED_KV_SUB)
        {
            for (int db = warp_id * 16; db < GLM_MLA_DV; db += GLM_MLA_TILED_WARPS * 16)
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_frag;
                wmma::fill_fragment(acc_frag, 0.0f);
                #pragma unroll
                for (int kb = 0; kb < GLM_MLA_TILED_KV_SUB; kb += 16)
                {
                    wmma::load_matrix_sync(a_frag, prob_smem + kb, GLM_MLA_TILED_KV_SUB);
                    wmma::load_matrix_sync(b_frag, latent + (sub_start + kb) * GLM_MLA_DQK + db, GLM_MLA_DQK);
                    wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                }
                float* tile = pv_tile_smem + warp_id * 16 * 16;
                wmma::store_matrix_sync(tile, acc_frag, 16, wmma::mem_row_major);
                __syncwarp();
                for (int e = lane_id; e < 16 * 16; e += 32)
                {
                    const int g = e >> 4;
                    const int d = db + (e & 15);
                    const int idx = g * GLM_MLA_DV + d;
                    o_smem[idx] = alpha_smem[g] * o_smem[idx] + tile[e];
                }
                __syncwarp();
            }
        }
        else
        {
            for (int i = tid; i < GLM_MLA_GROUP * GLM_MLA_DV; i += GLM_MLA_TILED_THREADS)
            {
                const int g = i / GLM_MLA_DV;
                const int d = i - g * GLM_MLA_DV;
                float pv = 0.0f;
                for (int n = 0; n < actual; ++n)
                    pv += score_smem[g * GLM_MLA_TILED_KV_SUB + n] * __half2float(latent[(sub_start + n) * GLM_MLA_DQK + d]);
                o_smem[i] = alpha_smem[g] * o_smem[i] + pv;
            }
        }
        __syncthreads();
    }

    for (int g = 0; g < GLM_MLA_GROUP; ++g)
    {
        const int h = head_start + g;
        float* dst = ws + (((uint64_t) h * (uint64_t) n_chunks + (uint64_t) chunk) * (uint64_t) (GLM_MLA_DV + 2));
        if (tid == 0)
        {
            dst[0] = m_smem[g];
            dst[1] = l_smem[g];
        }
        for (int d = tid; d < GLM_MLA_DV; d += GLM_MLA_TILED_THREADS)
            dst[2 + d] = o_smem[g * GLM_MLA_DV + d];
    }
}

__launch_bounds__(GLM_MLA_LLAMA_THREADS, 4)
__global__ void glm_mla_attn_llama16_decode_kernel
(
    const half*  __restrict__ q,       // [64, 576]
    const half*  __restrict__ latent,  // [L, 576], V is latent[:, :512]
    float*       __restrict__ ws,      // [64, n_chunks, 514]
    int64_t L,
    int64_t n_chunks,
    int64_t kv_chunk_size,
    float scale
)
{
    // F3 decode kernel, shaped after llama.cpp's 576/512 ncols=16 config:
    // 64 threads (2 warps), 16 query heads per block, 32 KV rows per online-softmax tile.
    namespace wmma = nvcuda::wmma;

    const int head_group = (int) blockIdx.x;
    const int64_t chunk = (int64_t) blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int head_start = head_group * GLM_MLA_GROUP;

    __shared__ float score_smem[GLM_MLA_GROUP * GLM_MLA_LLAMA_KV_SUB];
    __shared__ half prob_smem[GLM_MLA_GROUP * GLM_MLA_LLAMA_KV_SUB];
    __shared__ float o_smem[GLM_MLA_GROUP * GLM_MLA_DV];
    __shared__ float pv_tile_smem[GLM_MLA_LLAMA_WARPS * 16 * 16];
    __shared__ float m_smem[GLM_MLA_GROUP];
    __shared__ float l_smem[GLM_MLA_GROUP];
    __shared__ float alpha_smem[GLM_MLA_GROUP];

    for (int i = tid; i < GLM_MLA_GROUP * GLM_MLA_DV; i += GLM_MLA_LLAMA_THREADS)
        o_smem[i] = 0.0f;
    if (tid < GLM_MLA_GROUP)
    {
        m_smem[tid] = -INFINITY;
        l_smem[tid] = 0.0f;
    }
    __syncthreads();

    const int64_t kv_start = chunk * kv_chunk_size;
    const int64_t kv_end = min(kv_start + kv_chunk_size, L);

    for (int64_t sub_start = kv_start; sub_start < kv_end; sub_start += GLM_MLA_LLAMA_KV_SUB)
    {
        const int actual = (int) min((int64_t) GLM_MLA_LLAMA_KV_SUB, kv_end - sub_start);

        if (actual == GLM_MLA_LLAMA_KV_SUB)
        {
            const int n0 = warp_id * 16;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_frag;
            wmma::fill_fragment(acc_frag, 0.0f);

            #pragma unroll
            for (int kk = 0; kk < GLM_MLA_DQK; kk += 16)
            {
                wmma::load_matrix_sync(a_frag, q + head_start * GLM_MLA_DQK + kk, GLM_MLA_DQK);
                wmma::load_matrix_sync(b_frag, latent + (sub_start + n0) * GLM_MLA_DQK + kk, GLM_MLA_DQK);
                wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
            }
            wmma::store_matrix_sync(score_smem + n0, acc_frag, GLM_MLA_LLAMA_KV_SUB, wmma::mem_row_major);
        }
        else
        {
            for (int i = tid; i < GLM_MLA_GROUP * GLM_MLA_LLAMA_KV_SUB; i += GLM_MLA_LLAMA_THREADS)
                score_smem[i] = -INFINITY;
            __syncthreads();
            for (int i = tid; i < GLM_MLA_GROUP * actual; i += GLM_MLA_LLAMA_THREADS)
            {
                const int g = i / actual;
                const int n = i - g * actual;
                float s = 0.0f;
                const half* q_ptr = q + (head_start + g) * GLM_MLA_DQK;
                const half* k_ptr = latent + (sub_start + n) * GLM_MLA_DQK;
                #pragma unroll
                for (int kk = 0; kk < GLM_MLA_DQK; kk += 2)
                {
                    const half2 qh = *((const half2*) (q_ptr + kk));
                    const half2 kh = *((const half2*) (k_ptr + kk));
                    const float2 qf = __half22float2(qh);
                    const float2 kf = __half22float2(kh);
                    s += qf.x * kf.x + qf.y * kf.y;
                }
                score_smem[g * GLM_MLA_LLAMA_KV_SUB + n] = s;
            }
        }
        __syncthreads();

        if (tid < GLM_MLA_GROUP)
        {
            const int g = tid;
            float row_max = -INFINITY;
            #pragma unroll
            for (int n = 0; n < GLM_MLA_LLAMA_KV_SUB; ++n)
            {
                const float s = n < actual ? score_smem[g * GLM_MLA_LLAMA_KV_SUB + n] * scale : -INFINITY;
                row_max = fmaxf(row_max, s);
            }

            const float m_old = m_smem[g];
            const float l_old = l_smem[g];
            const float m_new = fmaxf(m_old, row_max);
            const float alpha = __expf(m_old - m_new);
            float l_sub = 0.0f;
            #pragma unroll
            for (int n = 0; n < GLM_MLA_LLAMA_KV_SUB; ++n)
            {
                float p = 0.0f;
                if (n < actual)
                {
                    p = __expf(score_smem[g * GLM_MLA_LLAMA_KV_SUB + n] * scale - m_new);
                    l_sub += p;
                }
                score_smem[g * GLM_MLA_LLAMA_KV_SUB + n] = p;
                prob_smem[g * GLM_MLA_LLAMA_KV_SUB + n] = __float2half_rn(p);
            }
            alpha_smem[g] = alpha;
            m_smem[g] = m_new;
            l_smem[g] = alpha * l_old + l_sub;
        }
        __syncthreads();

        if (actual == GLM_MLA_LLAMA_KV_SUB)
        {
            for (int db = warp_id * 16; db < GLM_MLA_DV; db += GLM_MLA_LLAMA_WARPS * 16)
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_frag;
                wmma::fill_fragment(acc_frag, 0.0f);
                #pragma unroll
                for (int kb = 0; kb < GLM_MLA_LLAMA_KV_SUB; kb += 16)
                {
                    wmma::load_matrix_sync(a_frag, prob_smem + kb, GLM_MLA_LLAMA_KV_SUB);
                    wmma::load_matrix_sync(b_frag, latent + (sub_start + kb) * GLM_MLA_DQK + db, GLM_MLA_DQK);
                    wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                }
                float* tile = pv_tile_smem + warp_id * 16 * 16;
                wmma::store_matrix_sync(tile, acc_frag, 16, wmma::mem_row_major);
                __syncwarp();
                for (int e = lane_id; e < 16 * 16; e += 32)
                {
                    const int g = e >> 4;
                    const int d = db + (e & 15);
                    const int idx = g * GLM_MLA_DV + d;
                    o_smem[idx] = alpha_smem[g] * o_smem[idx] + tile[e];
                }
                __syncwarp();
            }
        }
        else
        {
            for (int i = tid; i < GLM_MLA_GROUP * GLM_MLA_DV; i += GLM_MLA_LLAMA_THREADS)
            {
                const int g = i / GLM_MLA_DV;
                const int d = i - g * GLM_MLA_DV;
                float pv = 0.0f;
                for (int n = 0; n < actual; ++n)
                    pv += score_smem[g * GLM_MLA_LLAMA_KV_SUB + n] * __half2float(latent[(sub_start + n) * GLM_MLA_DQK + d]);
                o_smem[i] = alpha_smem[g] * o_smem[i] + pv;
            }
        }
        __syncthreads();
    }

    for (int g = 0; g < GLM_MLA_GROUP; ++g)
    {
        const int h = head_start + g;
        float* dst = ws + (((uint64_t) h * (uint64_t) n_chunks + (uint64_t) chunk) * (uint64_t) (GLM_MLA_DV + 2));
        if (tid == 0)
        {
            dst[0] = m_smem[g];
            dst[1] = l_smem[g];
        }
        for (int d = tid; d < GLM_MLA_DV; d += GLM_MLA_LLAMA_THREADS)
            dst[2 + d] = o_smem[g * GLM_MLA_DV + d];
    }
}

__global__ void glm_mla_attn_reduce_decode_kernel
(
    const float* __restrict__ ws,  // [64, n_chunks, 514]
    float*       __restrict__ out, // [64, 512]
    int64_t n_chunks
)
{
    const int h = (int) blockIdx.x;
    const int tid = threadIdx.x;
    const int d0 = tid * 2;
    const int d1 = d0 + 1;

    float m = -INFINITY;
    float l = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    for (int64_t chunk = 0; chunk < n_chunks; ++chunk)
    {
        const float* src = ws + (((uint64_t) h * (uint64_t) n_chunks + (uint64_t) chunk) * (uint64_t) (GLM_MLA_DV + 2));
        const float mc = src[0];
        const float lc = src[1];
        const float m_new = fmaxf(m, mc);
        const float alpha = __expf(m - m_new);
        const float beta = __expf(mc - m_new);
        o0 = alpha * o0 + beta * src[2 + d0];
        o1 = alpha * o1 + beta * src[2 + d1];
        l = alpha * l + beta * lc;
        m = m_new;
    }

    const float inv_l = 1.0f / l;
    out[h * GLM_MLA_DV + d0] = o0 * inv_l;
    out[h * GLM_MLA_DV + d1] = o1 * inv_l;
}

template<int G>
__global__ void glm_mla_attn_target_verify_kernel
(
    const half*    __restrict__ q,       // [64, S, 576]
    const half*    __restrict__ latent,  // [S, K, 576], gathered per query
    const int32_t* __restrict__ sel,     // [S, K], logical key positions
    float*         __restrict__ out,     // [64, S, 512]
    int S,
    int K,
    int64_t cache_start,
    float scale
)
{
    const int head_group = (int) blockIdx.x;
    const int qi = (int) blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int d0 = tid * 2;
    const int d1 = d0 + 1;
    const int head_start = head_group * G;
    const int64_t query_pos = cache_start + qi;

    __shared__ float partial_smem[G * GLM_MLA_WARPS];
    __shared__ float score_smem[G];

    float q0[G];
    float q1[G];
    #pragma unroll
    for (int g = 0; g < G; ++g)
    {
        const int h = head_start + g;
        const uint64_t q_off = ((uint64_t) h * (uint64_t) S + (uint64_t) qi) * (uint64_t) GLM_MLA_DQK + (uint64_t) d0;
        const half2 qh = *((const half2*) (q + q_off));
        const float2 qf = __half22float2(qh);
        q0[g] = qf.x;
        q1[g] = qf.y;
    }

    float m_reg[G];
    float l_reg[G];
    float o0_reg[G];
    float o1_reg[G];
    #pragma unroll
    for (int g = 0; g < G; ++g)
    {
        m_reg[g] = -INFINITY;
        l_reg[g] = 0.0f;
        o0_reg[g] = 0.0f;
        o1_reg[g] = 0.0f;
    }

    for (int n = 0; n < K; ++n)
    {
        const bool valid = (int64_t) sel[qi * K + n] <= query_pos;
        const uint64_t k_off = ((uint64_t) qi * (uint64_t) K + (uint64_t) n) * (uint64_t) GLM_MLA_DQK + (uint64_t) d0;
        const half2 k_reg = *((const half2*) (latent + k_off));
        const float2 kf = __half22float2(k_reg);

        float partial[G];
        #pragma unroll
        for (int g = 0; g < G; ++g)
            partial[g] = q0[g] * kf.x + q1[g] * kf.y;

        #pragma unroll
        for (int g = 0; g < G; ++g)
        {
            for (int mask = 16; mask > 0; mask >>= 1)
                partial[g] += __shfl_xor_sync(0xffffffff, partial[g], mask);
        }

        if (lane_id == 0)
        {
            #pragma unroll
            for (int g = 0; g < G; ++g)
                partial_smem[g * GLM_MLA_WARPS + warp_id] = partial[g];
        }
        __syncthreads();

        if (warp_id == 0 && lane_id < G)
        {
            const int g = lane_id;
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLM_MLA_WARPS; ++w)
                s += partial_smem[g * GLM_MLA_WARPS + w];
            score_smem[g] = s * scale;
        }
        __syncthreads();

        if (!valid)
            continue;

        float2 vf;
        if (tid < GLM_MLA_DV / 2)
        {
            const half2 v_reg = *((const half2*) (latent + k_off));
            vf = __half22float2(v_reg);
        }
        else
        {
            vf.x = 0.0f;
            vf.y = 0.0f;
        }

        #pragma unroll
        for (int g = 0; g < G; ++g)
        {
            const float s = score_smem[g];
            const float m_new = fmaxf(m_reg[g], s);
            const float alpha = __expf(m_reg[g] - m_new);
            const float exp_s = __expf(s - m_new);
            if (tid < GLM_MLA_DV / 2)
            {
                o0_reg[g] = alpha * o0_reg[g] + exp_s * vf.x;
                o1_reg[g] = alpha * o1_reg[g] + exp_s * vf.y;
            }
            l_reg[g] = alpha * l_reg[g] + exp_s;
            m_reg[g] = m_new;
        }
    }

    #pragma unroll
    for (int g = 0; g < G; ++g)
    {
        const int h = head_start + g;
        const float inv_l = 1.0f / l_reg[g];
        const uint64_t out_off = ((uint64_t) h * (uint64_t) S + (uint64_t) qi) * (uint64_t) GLM_MLA_DV + (uint64_t) d0;
        if (tid < GLM_MLA_DV / 2)
        {
            out[out_off] = o0_reg[g] * inv_l;
            out[out_off + 1] = o1_reg[g] * inv_l;
        }
    }
}

template<int G>
__global__ void glm_mla_attn_target_verify_paged_kernel
(
    const half*    __restrict__ q,            // [64, S, 576]
    const half*    __restrict__ k_cache,      // [pages, 256, 1, 576]
    const int32_t* __restrict__ block_table,  // [pages]
    const int32_t* __restrict__ sel,          // [S, K], logical key positions
    float*         __restrict__ out,          // [64, S, 512]
    int S,
    int K,
    int64_t cache_start,
    float scale
)
{
    const int head_group = (int) blockIdx.x;
    const int qi = (int) blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int d0 = tid * 2;
    const int d1 = d0 + 1;
    const int head_start = head_group * G;
    const int64_t query_pos = cache_start + qi;

    __shared__ float partial_smem[G * GLM_MLA_WARPS];
    __shared__ float score_smem[G];

    float q0[G];
    float q1[G];
    #pragma unroll
    for (int g = 0; g < G; ++g)
    {
        const int h = head_start + g;
        const uint64_t q_off = ((uint64_t) h * (uint64_t) S + (uint64_t) qi) * (uint64_t) GLM_MLA_DQK + (uint64_t) d0;
        const half2 qh = *((const half2*) (q + q_off));
        const float2 qf = __half22float2(qh);
        q0[g] = qf.x;
        q1[g] = qf.y;
    }

    float m_reg[G];
    float l_reg[G];
    float o0_reg[G];
    float o1_reg[G];
    #pragma unroll
    for (int g = 0; g < G; ++g)
    {
        m_reg[g] = -INFINITY;
        l_reg[g] = 0.0f;
        o0_reg[g] = 0.0f;
        o1_reg[g] = 0.0f;
    }

    for (int n = 0; n < K; ++n)
    {
        const int32_t logical_pos = sel[qi * K + n];
        const bool valid = logical_pos >= 0 && (int64_t) logical_pos <= query_pos;
        const int32_t logical_page = logical_pos / GLM_MLA_PAGE_SIZE;
        const int32_t offset_in_page = logical_pos - logical_page * GLM_MLA_PAGE_SIZE;
        const int32_t physical_page = block_table[logical_page];
        const uint64_t k_off = (
            ((uint64_t) physical_page * (uint64_t) GLM_MLA_PAGE_SIZE + (uint64_t) offset_in_page) *
            (uint64_t) GLM_MLA_DQK + (uint64_t) d0
        );
        const half2 k_reg = *((const half2*) (k_cache + k_off));
        const float2 kf = __half22float2(k_reg);

        float partial[G];
        #pragma unroll
        for (int g = 0; g < G; ++g)
            partial[g] = q0[g] * kf.x + q1[g] * kf.y;

        #pragma unroll
        for (int g = 0; g < G; ++g)
        {
            for (int mask = 16; mask > 0; mask >>= 1)
                partial[g] += __shfl_xor_sync(0xffffffff, partial[g], mask);
        }

        if (lane_id == 0)
        {
            #pragma unroll
            for (int g = 0; g < G; ++g)
                partial_smem[g * GLM_MLA_WARPS + warp_id] = partial[g];
        }
        __syncthreads();

        if (warp_id == 0 && lane_id < G)
        {
            const int g = lane_id;
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLM_MLA_WARPS; ++w)
                s += partial_smem[g * GLM_MLA_WARPS + w];
            score_smem[g] = s * scale;
        }
        __syncthreads();

        if (!valid)
            continue;

        float2 vf;
        if (tid < GLM_MLA_DV / 2)
        {
            const half2 v_reg = *((const half2*) (k_cache + k_off));
            vf = __half22float2(v_reg);
        }
        else
        {
            vf.x = 0.0f;
            vf.y = 0.0f;
        }

        #pragma unroll
        for (int g = 0; g < G; ++g)
        {
            const float s = score_smem[g];
            const float m_new = fmaxf(m_reg[g], s);
            const float alpha = __expf(m_reg[g] - m_new);
            const float exp_s = __expf(s - m_new);
            if (tid < GLM_MLA_DV / 2)
            {
                o0_reg[g] = alpha * o0_reg[g] + exp_s * vf.x;
                o1_reg[g] = alpha * o1_reg[g] + exp_s * vf.y;
            }
            l_reg[g] = alpha * l_reg[g] + exp_s;
            m_reg[g] = m_new;
        }
    }

    #pragma unroll
    for (int g = 0; g < G; ++g)
    {
        const int h = head_start + g;
        const float inv_l = 1.0f / l_reg[g];
        const uint64_t out_off = ((uint64_t) h * (uint64_t) S + (uint64_t) qi) * (uint64_t) GLM_MLA_DV + (uint64_t) d0;
        if (tid < GLM_MLA_DV / 2)
        {
            out[out_off] = o0_reg[g] * inv_l;
            out[out_off + 1] = o1_reg[g] * inv_l;
        }
    }
}

// Graph-safe variant: identical to the above but reads cache_start from a
// device tensor pointer instead of a baked kernel-scalar argument. This allows
// a captured CUDA graph to replay with a different cs each step.
template<int G>
__global__ void glm_mla_attn_target_verify_paged_graph_kernel
(
    const half*    __restrict__ q,            // [64, S, 576]
    const half*    __restrict__ k_cache,      // [pages, 256, 1, 576]
    const int32_t* __restrict__ block_table,  // [pages]
    const int32_t* __restrict__ sel,          // [S, K], logical key positions
    float*         __restrict__ out,          // [64, S, 512]
    int S,
    int K,
    const int32_t* __restrict__ cs_ptr,       // [1] device tensor: cache_start
    float scale
)
{
    const int head_group = (int) blockIdx.x;
    const int qi = (int) blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int d0 = tid * 2;
    const int d1 = d0 + 1;
    const int head_start = head_group * G;
    const int64_t query_pos = (int64_t) cs_ptr[0] + qi;

    __shared__ float partial_smem[G * GLM_MLA_WARPS];
    __shared__ float score_smem[G];

    float q0[G];
    float q1[G];
    #pragma unroll
    for (int g = 0; g < G; ++g)
    {
        const int h = head_start + g;
        const uint64_t q_off = ((uint64_t) h * (uint64_t) S + (uint64_t) qi) * (uint64_t) GLM_MLA_DQK + (uint64_t) d0;
        const half2 qh = *((const half2*) (q + q_off));
        const float2 qf = __half22float2(qh);
        q0[g] = qf.x;
        q1[g] = qf.y;
    }

    float m_reg[G];
    float l_reg[G];
    float o0_reg[G];
    float o1_reg[G];
    #pragma unroll
    for (int g = 0; g < G; ++g)
    {
        m_reg[g] = -INFINITY;
        l_reg[g] = 0.0f;
        o0_reg[g] = 0.0f;
        o1_reg[g] = 0.0f;
    }

    for (int n = 0; n < K; ++n)
    {
        const int32_t logical_pos = sel[qi * K + n];
        const bool valid = logical_pos >= 0 && (int64_t) logical_pos <= query_pos;
        const int32_t logical_page = logical_pos / GLM_MLA_PAGE_SIZE;
        const int32_t offset_in_page = logical_pos - logical_page * GLM_MLA_PAGE_SIZE;
        const int32_t physical_page = block_table[logical_page];
        const uint64_t k_off = (
            ((uint64_t) physical_page * (uint64_t) GLM_MLA_PAGE_SIZE + (uint64_t) offset_in_page) *
            (uint64_t) GLM_MLA_DQK + (uint64_t) d0
        );
        const half2 k_reg = *((const half2*) (k_cache + k_off));
        const float2 kf = __half22float2(k_reg);

        float partial[G];
        #pragma unroll
        for (int g = 0; g < G; ++g)
            partial[g] = q0[g] * kf.x + q1[g] * kf.y;

        #pragma unroll
        for (int g = 0; g < G; ++g)
        {
            for (int mask = 16; mask > 0; mask >>= 1)
                partial[g] += __shfl_xor_sync(0xffffffff, partial[g], mask);
        }

        if (lane_id == 0)
        {
            #pragma unroll
            for (int g = 0; g < G; ++g)
                partial_smem[g * GLM_MLA_WARPS + warp_id] = partial[g];
        }
        __syncthreads();

        if (warp_id == 0 && lane_id < G)
        {
            const int g = lane_id;
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLM_MLA_WARPS; ++w)
                s += partial_smem[g * GLM_MLA_WARPS + w];
            score_smem[g] = s * scale;
        }
        __syncthreads();

        if (!valid)
            continue;

        float2 vf;
        if (tid < GLM_MLA_DV / 2)
        {
            const half2 v_reg = *((const half2*) (k_cache + k_off));
            vf = __half22float2(v_reg);
        }
        else
        {
            vf.x = 0.0f;
            vf.y = 0.0f;
        }

        #pragma unroll
        for (int g = 0; g < G; ++g)
        {
            const float s = score_smem[g];
            const float m_new = fmaxf(m_reg[g], s);
            const float alpha = __expf(m_reg[g] - m_new);
            const float exp_s = __expf(s - m_new);
            if (tid < GLM_MLA_DV / 2)
            {
                o0_reg[g] = alpha * o0_reg[g] + exp_s * vf.x;
                o1_reg[g] = alpha * o1_reg[g] + exp_s * vf.y;
            }
            l_reg[g] = alpha * l_reg[g] + exp_s;
            m_reg[g] = m_new;
        }
    }

    #pragma unroll
    for (int g = 0; g < G; ++g)
    {
        const int h = head_start + g;
        const float inv_l = 1.0f / l_reg[g];
        const uint64_t out_off = ((uint64_t) h * (uint64_t) S + (uint64_t) qi) * (uint64_t) GLM_MLA_DV + (uint64_t) d0;
        if (tid < GLM_MLA_DV / 2)
        {
            out[out_off] = o0_reg[g] * inv_l;
            out[out_off + 1] = o1_reg[g] * inv_l;
        }
    }
}

} // namespace

void glm_mla_attn_decode
(
    const at::Tensor& q,
    const at::Tensor& latent,
    const at::Tensor& out,
    int kv_chunk_size,
    float sm_scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(q, kFloat);
    TORCH_CHECK_DTYPE(latent, kHalf);
    TORCH_CHECK_DTYPE(out, kFloat);

    TORCH_CHECK(q.is_cuda(), "q must be CUDA");
    TORCH_CHECK(latent.is_cuda(), "latent must be CUDA");
    TORCH_CHECK(out.is_cuda(), "out must be CUDA");
    TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
    TORCH_CHECK(latent.is_contiguous(), "latent must be contiguous");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous");

    TORCH_CHECK(q.dim() == 2, "q must be rank-2 [64, 576]");
    TORCH_CHECK(latent.dim() == 2, "latent must be rank-2 [L, 576]");
    TORCH_CHECK(out.dim() == 2, "out must be rank-2 [64, 512]");
    TORCH_CHECK(q.size(0) == GLM_MLA_HEADS && q.size(1) == GLM_MLA_DQK, "q must be [64, 576]");
    TORCH_CHECK(latent.size(1) == GLM_MLA_DQK, "latent must be [L, 576]");
    TORCH_CHECK(out.size(0) == GLM_MLA_HEADS && out.size(1) == GLM_MLA_DV, "out must be [64, 512]");
    TORCH_CHECK(q.get_device() == latent.get_device() && q.get_device() == out.get_device(), "all tensors must be on same CUDA device");
    TORCH_CHECK(kv_chunk_size > 0, "kv_chunk_size must be positive");

    const int64_t L = latent.size(0);
    TORCH_CHECK(L > 0, "latent length must be positive");

    int64_t n_chunks = (L + kv_chunk_size - 1) / kv_chunk_size;
    const uint64_t ws_numel = WORKSPACE_SIZE / sizeof(float);
    while ((uint64_t) GLM_MLA_HEADS * (uint64_t) n_chunks * (uint64_t) (GLM_MLA_DV + 2) > ws_numel)
    {
        kv_chunk_size *= 2;
        n_chunks = (L + kv_chunk_size - 1) / kv_chunk_size;
    }

    const float scale = sm_scale == 0.0f ? rsqrtf((float) GLM_MLA_DQK) : sm_scale;
    float* ws_ptr = (float*) DevCtx::instance().get_ws(q.get_device());

    dim3 grid1(GLM_MLA_HEAD_GROUPS, (uint32_t) n_chunks);
    dim3 grid2(GLM_MLA_HEADS);

    glm_mla_attn_chunked_decode_kernel<GLM_MLA_GROUP><<<grid1, GLM_MLA_THREADS, 0, stream>>>(
        q.data_ptr<float>(),
        (const half*) latent.data_ptr(),
        ws_ptr,
        L,
        n_chunks,
        (int64_t) kv_chunk_size,
        scale
    );
    cuda_check(cudaPeekAtLastError());

    glm_mla_attn_reduce_decode_kernel<<<grid2, GLM_MLA_DV / 2, 0, stream>>>(
        ws_ptr,
        out.data_ptr<float>(),
        n_chunks
    );
    cuda_check(cudaPeekAtLastError());
}

void glm_mla_attn_target_verify
(
    const at::Tensor& q,
    const at::Tensor& latent,
    const at::Tensor& sel,
    const at::Tensor& out,
    int64_t cache_start,
    float sm_scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(q, kHalf);
    TORCH_CHECK_DTYPE(latent, kHalf);
    TORCH_CHECK_DTYPE(sel, kInt);
    TORCH_CHECK_DTYPE(out, kFloat);

    TORCH_CHECK(q.is_cuda(), "q must be CUDA");
    TORCH_CHECK(latent.is_cuda(), "latent must be CUDA");
    TORCH_CHECK(sel.is_cuda(), "sel must be CUDA");
    TORCH_CHECK(out.is_cuda(), "out must be CUDA");
    TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
    TORCH_CHECK(latent.is_contiguous(), "latent must be contiguous");
    TORCH_CHECK(sel.is_contiguous(), "sel must be contiguous");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous");

    TORCH_CHECK(q.dim() == 3, "q must be rank-3 [64, S, 576]");
    TORCH_CHECK(latent.dim() == 3, "latent must be rank-3 [S, K, 576]");
    TORCH_CHECK(sel.dim() == 2, "sel must be rank-2 [S, K]");
    TORCH_CHECK(out.dim() == 3, "out must be rank-3 [64, S, 512]");
    TORCH_CHECK(q.size(0) == GLM_MLA_HEADS && q.size(2) == GLM_MLA_DQK, "q must be [64, S, 576]");
    TORCH_CHECK(latent.size(0) == q.size(1) && latent.size(2) == GLM_MLA_DQK, "latent must be [S, K, 576]");
    TORCH_CHECK(sel.size(0) == q.size(1) && sel.size(1) == latent.size(1), "sel must be [S, K]");
    TORCH_CHECK(out.size(0) == GLM_MLA_HEADS && out.size(1) == q.size(1) && out.size(2) == GLM_MLA_DV, "out must be [64, S, 512]");
    TORCH_CHECK(q.get_device() == latent.get_device() && q.get_device() == sel.get_device() && q.get_device() == out.get_device(), "all tensors must be on same CUDA device");
    TORCH_CHECK(q.size(1) > 0 && latent.size(1) > 0, "S and K must be positive");

    const float scale = sm_scale == 0.0f ? rsqrtf((float) GLM_MLA_DQK) : sm_scale;
    dim3 grid(GLM_MLA_HEAD_GROUPS, (uint32_t) q.size(1));
    glm_mla_attn_target_verify_kernel<GLM_MLA_GROUP><<<grid, GLM_MLA_THREADS, 0, stream>>>(
        (const half*) q.data_ptr(),
        (const half*) latent.data_ptr(),
        sel.data_ptr<int32_t>(),
        out.data_ptr<float>(),
        (int) q.size(1),
        (int) latent.size(1),
        cache_start,
        scale
    );
    cuda_check(cudaPeekAtLastError());
}

void glm_mla_attn_target_verify_paged
(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& block_table,
    const at::Tensor& sel,
    const at::Tensor& out,
    int64_t cache_start,
    float sm_scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(q, kHalf);
    TORCH_CHECK_DTYPE(k_cache, kHalf);
    TORCH_CHECK_DTYPE(block_table, kInt);
    TORCH_CHECK_DTYPE(sel, kInt);
    TORCH_CHECK_DTYPE(out, kFloat);

    TORCH_CHECK(q.is_cuda(), "q must be CUDA");
    TORCH_CHECK(k_cache.is_cuda(), "k_cache must be CUDA");
    TORCH_CHECK(block_table.is_cuda(), "block_table must be CUDA");
    TORCH_CHECK(sel.is_cuda(), "sel must be CUDA");
    TORCH_CHECK(out.is_cuda(), "out must be CUDA");
    TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
    TORCH_CHECK(k_cache.is_contiguous(), "k_cache must be contiguous");
    TORCH_CHECK(block_table.is_contiguous(), "block_table must be contiguous");
    TORCH_CHECK(sel.is_contiguous(), "sel must be contiguous");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous");

    TORCH_CHECK(q.dim() == 3, "q must be rank-3 [64, S, 576]");
    TORCH_CHECK(k_cache.dim() == 4, "k_cache must be rank-4 [pages, 256, 1, 576]");
    TORCH_CHECK(block_table.dim() == 2, "block_table must be rank-2 [1, pages]");
    TORCH_CHECK(sel.dim() == 2, "sel must be rank-2 [S, K]");
    TORCH_CHECK(out.dim() == 3, "out must be rank-3 [64, S, 512]");
    TORCH_CHECK(q.size(0) == GLM_MLA_HEADS && q.size(2) == GLM_MLA_DQK, "q must be [64, S, 576]");
    TORCH_CHECK(k_cache.size(1) == GLM_MLA_PAGE_SIZE && k_cache.size(2) == 1 && k_cache.size(3) == GLM_MLA_DQK, "k_cache must be [pages, 256, 1, 576]");
    TORCH_CHECK(block_table.size(0) == 1, "block_table must have batch size 1");
    TORCH_CHECK(sel.size(0) == q.size(1), "sel must be [S, K]");
    TORCH_CHECK(out.size(0) == GLM_MLA_HEADS && out.size(1) == q.size(1) && out.size(2) == GLM_MLA_DV, "out must be [64, S, 512]");
    TORCH_CHECK(q.get_device() == k_cache.get_device() && q.get_device() == block_table.get_device() && q.get_device() == sel.get_device() && q.get_device() == out.get_device(), "all tensors must be on same CUDA device");
    TORCH_CHECK(q.size(1) > 0 && sel.size(1) > 0, "S and K must be positive");

    const float scale = sm_scale == 0.0f ? rsqrtf((float) GLM_MLA_DQK) : sm_scale;
    dim3 grid(GLM_MLA_HEAD_GROUPS, (uint32_t) q.size(1));
    glm_mla_attn_target_verify_paged_kernel<GLM_MLA_GROUP><<<grid, GLM_MLA_THREADS, 0, stream>>>(
        (const half*) q.data_ptr(),
        (const half*) k_cache.data_ptr(),
        block_table.data_ptr<int32_t>(),
        sel.data_ptr<int32_t>(),
        out.data_ptr<float>(),
        (int) q.size(1),
        (int) sel.size(1),
        cache_start,
        scale
    );
    cuda_check(cudaPeekAtLastError());
}

// Graph-safe variant: cache_start read from device tensor so the kernel
// can be captured in a CUDA graph and replayed with a different cs.
void glm_mla_attn_target_verify_paged_graph
(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& block_table,
    const at::Tensor& sel,
    const at::Tensor& out,
    const at::Tensor& cs_dev,
    float sm_scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(q, kHalf);
    TORCH_CHECK_DTYPE(k_cache, kHalf);
    TORCH_CHECK_DTYPE(block_table, kInt);
    TORCH_CHECK_DTYPE(sel, kInt);
    TORCH_CHECK_DTYPE(out, kFloat);
    TORCH_CHECK_DTYPE(cs_dev, kInt);

    TORCH_CHECK(q.is_cuda(), "q must be CUDA");
    TORCH_CHECK(cs_dev.is_cuda(), "cs_dev must be CUDA");
    TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
    TORCH_CHECK(cs_dev.is_contiguous(), "cs_dev must be contiguous");
    TORCH_CHECK(cs_dev.numel() == 1, "cs_dev must be scalar [1]");

    TORCH_CHECK(q.dim() == 3, "q must be rank-3 [64, S, 576]");
    TORCH_CHECK(k_cache.dim() == 4, "k_cache must be rank-4 [pages, 256, 1, 576]");
    TORCH_CHECK(block_table.dim() == 2, "block_table must be rank-2 [1, pages]");
    TORCH_CHECK(sel.dim() == 2, "sel must be rank-2 [S, K]");
    TORCH_CHECK(out.dim() == 3, "out must be rank-3 [64, S, 512]");
    TORCH_CHECK(q.size(0) == GLM_MLA_HEADS && q.size(2) == GLM_MLA_DQK, "q must be [64, S, 576]");
    TORCH_CHECK(k_cache.size(1) == GLM_MLA_PAGE_SIZE && k_cache.size(2) == 1 && k_cache.size(3) == GLM_MLA_DQK, "k_cache must be [pages, 256, 1, 576]");
    TORCH_CHECK(block_table.size(0) == 1, "block_table must have batch size 1");
    TORCH_CHECK(sel.size(0) == q.size(1), "sel must be [S, K]");
    TORCH_CHECK(out.size(0) == GLM_MLA_HEADS && out.size(1) == q.size(1) && out.size(2) == GLM_MLA_DV, "out must be [64, S, 512]");
    TORCH_CHECK(q.get_device() == k_cache.get_device() && q.get_device() == block_table.get_device() && q.get_device() == sel.get_device() && q.get_device() == out.get_device(), "all tensors must be on same CUDA device");

    const float scale = sm_scale == 0.0f ? rsqrtf((float) GLM_MLA_DQK) : sm_scale;
    const int32_t* cs_ptr = cs_dev.data_ptr<int32_t>();
    dim3 grid(GLM_MLA_HEAD_GROUPS, (uint32_t) q.size(1));
    glm_mla_attn_target_verify_paged_graph_kernel<GLM_MLA_GROUP><<<grid, GLM_MLA_THREADS, 0, stream>>>(
        (const half*) q.data_ptr(),
        (const half*) k_cache.data_ptr(),
        block_table.data_ptr<int32_t>(),
        sel.data_ptr<int32_t>(),
        out.data_ptr<float>(),
        (int) q.size(1),
        (int) sel.size(1),
        cs_ptr,
        scale
    );
    cuda_check(cudaPeekAtLastError());
}

void glm_mla_attn_decode_tiled
(
    const at::Tensor& q,
    const at::Tensor& latent,
    const at::Tensor& out,
    int kv_chunk_size,
    float sm_scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(q, kHalf);
    TORCH_CHECK_DTYPE(latent, kHalf);
    TORCH_CHECK_DTYPE(out, kFloat);

    TORCH_CHECK(q.is_cuda(), "q must be CUDA");
    TORCH_CHECK(latent.is_cuda(), "latent must be CUDA");
    TORCH_CHECK(out.is_cuda(), "out must be CUDA");
    TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
    TORCH_CHECK(latent.is_contiguous(), "latent must be contiguous");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous");

    TORCH_CHECK(q.dim() == 2, "q must be rank-2 [64, 576]");
    TORCH_CHECK(latent.dim() == 2, "latent must be rank-2 [L, 576]");
    TORCH_CHECK(out.dim() == 2, "out must be rank-2 [64, 512]");
    TORCH_CHECK(q.size(0) == GLM_MLA_HEADS && q.size(1) == GLM_MLA_DQK, "q must be [64, 576]");
    TORCH_CHECK(latent.size(1) == GLM_MLA_DQK, "latent must be [L, 576]");
    TORCH_CHECK(out.size(0) == GLM_MLA_HEADS && out.size(1) == GLM_MLA_DV, "out must be [64, 512]");
    TORCH_CHECK(q.get_device() == latent.get_device() && q.get_device() == out.get_device(), "all tensors must be on same CUDA device");
    TORCH_CHECK(kv_chunk_size > 0, "kv_chunk_size must be positive");

    const int64_t L = latent.size(0);
    TORCH_CHECK(L > 0, "latent length must be positive");

    kv_chunk_size = ((kv_chunk_size + GLM_MLA_TILED_KV_SUB - 1) / GLM_MLA_TILED_KV_SUB) * GLM_MLA_TILED_KV_SUB;
    int64_t n_chunks = (L + kv_chunk_size - 1) / kv_chunk_size;
    const uint64_t ws_numel = WORKSPACE_SIZE / sizeof(float);
    while ((uint64_t) GLM_MLA_HEADS * (uint64_t) n_chunks * (uint64_t) (GLM_MLA_DV + 2) > ws_numel)
    {
        kv_chunk_size *= 2;
        n_chunks = (L + kv_chunk_size - 1) / kv_chunk_size;
    }

    const float scale = sm_scale == 0.0f ? rsqrtf((float) GLM_MLA_DQK) : sm_scale;
    float* ws_ptr = (float*) DevCtx::instance().get_ws(q.get_device());

    dim3 grid1(GLM_MLA_HEAD_GROUPS, (uint32_t) n_chunks);
    dim3 grid2(GLM_MLA_HEADS);

    glm_mla_attn_tiled_decode_kernel<<<grid1, GLM_MLA_TILED_THREADS, 0, stream>>>(
        (const half*) q.data_ptr(),
        (const half*) latent.data_ptr(),
        ws_ptr,
        L,
        n_chunks,
        (int64_t) kv_chunk_size,
        scale
    );
    cuda_check(cudaPeekAtLastError());

    glm_mla_attn_reduce_decode_kernel<<<grid2, GLM_MLA_DV / 2, 0, stream>>>(
        ws_ptr,
        out.data_ptr<float>(),
        n_chunks
    );
    cuda_check(cudaPeekAtLastError());
}


void glm_mla_attn_decode_llama
(
    const at::Tensor& q,
    const at::Tensor& latent,
    const at::Tensor& out,
    int kv_chunk_size,
    float sm_scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(q, kHalf);
    TORCH_CHECK_DTYPE(latent, kHalf);
    TORCH_CHECK_DTYPE(out, kFloat);

    TORCH_CHECK(q.is_cuda(), "q must be CUDA");
    TORCH_CHECK(latent.is_cuda(), "latent must be CUDA");
    TORCH_CHECK(out.is_cuda(), "out must be CUDA");
    TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
    TORCH_CHECK(latent.is_contiguous(), "latent must be contiguous");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous");

    TORCH_CHECK(q.dim() == 2, "q must be rank-2 [64, 576]");
    TORCH_CHECK(latent.dim() == 2, "latent must be rank-2 [L, 576]");
    TORCH_CHECK(out.dim() == 2, "out must be rank-2 [64, 512]");
    TORCH_CHECK(q.size(0) == GLM_MLA_HEADS && q.size(1) == GLM_MLA_DQK, "q must be [64, 576]");
    TORCH_CHECK(latent.size(1) == GLM_MLA_DQK, "latent must be [L, 576]");
    TORCH_CHECK(out.size(0) == GLM_MLA_HEADS && out.size(1) == GLM_MLA_DV, "out must be [64, 512]");
    TORCH_CHECK(q.get_device() == latent.get_device() && q.get_device() == out.get_device(), "all tensors must be on same CUDA device");
    TORCH_CHECK(kv_chunk_size > 0, "kv_chunk_size must be positive");

    const int64_t L = latent.size(0);
    TORCH_CHECK(L > 0, "latent length must be positive");

    kv_chunk_size = ((kv_chunk_size + GLM_MLA_LLAMA_KV_SUB - 1) / GLM_MLA_LLAMA_KV_SUB) * GLM_MLA_LLAMA_KV_SUB;
    int64_t n_chunks = (L + kv_chunk_size - 1) / kv_chunk_size;
    const uint64_t ws_numel = WORKSPACE_SIZE / sizeof(float);
    while ((uint64_t) GLM_MLA_HEADS * (uint64_t) n_chunks * (uint64_t) (GLM_MLA_DV + 2) > ws_numel)
    {
        kv_chunk_size *= 2;
        n_chunks = (L + kv_chunk_size - 1) / kv_chunk_size;
    }

    const float scale = sm_scale == 0.0f ? rsqrtf((float) GLM_MLA_DQK) : sm_scale;
    float* ws_ptr = (float*) DevCtx::instance().get_ws(q.get_device());

    dim3 grid1(GLM_MLA_HEAD_GROUPS, (uint32_t) n_chunks);
    dim3 grid2(GLM_MLA_HEADS);

    glm_mla_attn_llama16_decode_kernel<<<grid1, GLM_MLA_LLAMA_THREADS, 0, stream>>>(
        (const half*) q.data_ptr(),
        (const half*) latent.data_ptr(),
        ws_ptr,
        L,
        n_chunks,
        (int64_t) kv_chunk_size,
        scale
    );
    cuda_check(cudaPeekAtLastError());

    glm_mla_attn_reduce_decode_kernel<<<grid2, GLM_MLA_DV / 2, 0, stream>>>(
        ws_ptr,
        out.data_ptr<float>(),
        n_chunks
    );
    cuda_check(cudaPeekAtLastError());
}
