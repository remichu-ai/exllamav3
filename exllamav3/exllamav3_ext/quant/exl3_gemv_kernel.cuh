#pragma once

// F2 Track B: scalar FMA M=1 GEMV for the EXL3 trellis.
//
// Design (see GLM/Fable_handover.md F2 Track B):
//   - Grid:  (N/16) blocks, one per 16-column N-tile.
//   - Block: (32, SPLIT_K, 1) threads = SPLIT_K warps. Each warp owns a K-slice.
//   - Accumulation: scalar fp16*fp16+fp32 FMA (no tensor cores — bandwidth-bound at M=1).
//   - Per trellis block (256 weights, 16K x 16N), a warp's 32 lanes each decode 8
//     weights via dq_dispatch. Lane L's 8 weights map (via tensor_core_perm) to
//     k-locals {r0,r0+1,r0+8,r0+9} and n-locals {c0,c0+8}, where r0=(L%4)*2,
//     c0=L/4. So lanes {4q..4q+3} collectively cover all 16 k-locals for
//     n-locals q and q+8. A 4-lane shuffle-xor reduces those 4 lanes.
//   - Cross-warp reduction in shared memory (no atomicAdd, no second kernel).
//
// frag0/frag1 from dq_dispatch each hold a FragB = Vec<half2,2> = 4 halfs.
// The 8 decoded weights in (frag0, frag1) are ordered by trellis position
// t = lane*8 + {0..7}, i.e.:
//   frag0[0] = half2{w[t0], w[t1]}   k={r0,r0+1}  n=c0
//   frag0[1] = half2{w[t2], w[t3]}   k={r0+8,r0+9} n=c0
//   frag1[0] = half2{w[t4], w[t5]}   k={r0,r0+1}  n=c0+8
//   frag1[1] = half2{w[t6], w[t7]}   k={r0+8,r0+9} n=c0+8

#define TILESIZE_N 16  // one trellis block worth of output columns per block

#include "../ptx.cuh"
#include "exl3_dq.cuh"

template <int cb>
__device__ __forceinline__ void dq8_aligned_8bits_regs
(
    uint32_t previous,
    uint32_t current,
    uint32_t next,
    FragB& frag0,
    FragB& frag1
)
{
    uint32_t w0 = fshift(current, previous, 24) & 0xffff;
    uint32_t w1 = fshift(current, previous, 16) & 0xffff;
    uint32_t w2 = fshift(current, previous, 8) & 0xffff;
    uint32_t w3 = current & 0xffff;
    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);

    w0 = fshift(next, current, 24) & 0xffff;
    w1 = fshift(next, current, 16) & 0xffff;
    w2 = fshift(next, current, 8) & 0xffff;
    w3 = next & 0xffff;
    frag1[0] = decode_3inst_2<cb>(w0, w1);
    frag1[1] = decode_3inst_2<cb>(w2, w3);
}

template <int bits, bool c_fp32, int cb, int SPLIT_K>
__global__
__launch_bounds__(32 * SPLIT_K, 2)
void exl3_gemv_kernel
(
    const half* __restrict__  A,
    const uint16_t* __restrict__ B,
    void* __restrict__ C,
    const int __grid_constant__ size_k,
    const int __grid_constant__ size_n
)
{
    const int lane = threadIdx.x;           // 0..31
    const int warp = threadIdx.y;           // 0..SPLIT_K-1
    const int tile_n = blockIdx.x;          // 0..(size_n/16 - 1)
    const int wid = warp * 32 + lane;       // global thread id within block

    const int tiles_k = size_k / 16;
    const int tiles_n = size_n / 16;

    // Per-warp K-slice (contiguous tiles — contiguous K reads stream better).
    const int tiles_per_warp = tiles_k / SPLIT_K;
    const int k_tile_start = warp * tiles_per_warp;
    // Remainder tiles (tiles_k % SPLIT_K) are assigned to the last warps.
    const int remainder = tiles_k - tiles_per_warp * SPLIT_K;
    const int extra_start = SPLIT_K * tiles_per_warp;
    // Warps [SPLIT_K-remainder .. SPLIT_K-1] each take one extra tile at the end.
    int k_tile_end = k_tile_start + tiles_per_warp;
    int k_extra = -1;
    if (remainder > 0)
    {
        int rem_idx = warp - (SPLIT_K - remainder);
        if (rem_idx >= 0) k_extra = extra_start + rem_idx;
    }

    // Lane geometry within a 16x16 trellis block (from tensor_core_perm).
    // group = lane / 4? No — group = lane (each lane IS one group of 8 weights).
    // r0 = (lane % 4) * 2, covering k-locals {r0, r0+1, r0+8, r0+9}.
    // c0 = lane / 4, covering n-locals {c0, c0+8}.
    const int r0 = (lane % 4) * 2;          // 0,2,4,6,8,10,12,14
    const int c0 = lane / 4;                // 0..7
    const int n_base = tile_n * 16;         // global N offset for this block

    // Two accumulators: one for n-local c0, one for n-local c0+8.
    float acc0 = 0.0f;   // n = c0
    float acc8 = 0.0f;   // n = c0 + 8

    // B block stride: one trellis block = 256*bits/8 bytes = bits*32 bytes.
    const int block_bytes = bits * 32;
    // B layout: (tiles_k, tiles_n, 16*bits) as uint16 → stride in uint16 elements.
    const int b_block_stride_n = block_bytes / 2;                       // uint16s per block in N
    const int b_block_stride_k = b_block_stride_n * tiles_n;            // uint16s per block in K

    const uint16_t* B_base = B + tile_n * b_block_stride_n;

    auto accumulate_tile = [&](int k_tile, FragB& frag0, FragB& frag1)
    {
        // Load the 4 activation values this lane needs.
        // k_base = k_tile * 16 (global K index of this block).
        const int k_base = k_tile * 16;
        const half* x = A;
        half2 x01 = *(half2*)(x + k_base + r0);       // {x[r0], x[r0+1]}
        half2 x89 = *(half2*)(x + k_base + r0 + 8);   // {x[r0+8], x[r0+9]}

        // frag0 = { {w[r0],w[r0+1]}, {w[r0+8],w[r0+9]} } at n=c0
        // frag1 = { {w[r0],w[r0+1]}, {w[r0+8],w[r0+9]} } at n=c0+8
        float2 f01 = __half22float2(frag0[0]);
        float2 f89 = __half22float2(frag0[1]);
        float2 x01f = __half22float2(x01);
        float2 x89f = __half22float2(x89);

        // acc0 += w[r0]*x[r0] + w[r0+1]*x[r0+1] + w[r0+8]*x[r0+8] + w[r0+9]*x[r0+9]
        acc0 = fmaf(f01.x, x01f.x, acc0);
        acc0 = fmaf(f01.y, x01f.y, acc0);
        acc0 = fmaf(f89.x, x89f.x, acc0);
        acc0 = fmaf(f89.y, x89f.y, acc0);

        // Same weights (n-local c0+8) against the same activations.
        float2 g01 = __half22float2(frag1[0]);
        float2 g89 = __half22float2(frag1[1]);
        acc8 = fmaf(g01.x, x01f.x, acc8);
        acc8 = fmaf(g01.y, x01f.y, acc8);
        acc8 = fmaf(g89.x, x89f.x, acc8);
        acc8 = fmaf(g89.y, x89f.y, acc8);
    };

    auto process_tile = [&](int k_tile)
    {
        const uint16_t* block_ptr = B_base + k_tile * b_block_stride_k;
        FragB frag0, frag1;
        dq_dispatch<bits, cb>((const uint32_t*)block_ptr, lane * 8, frag0, frag1);
        accumulate_tile(k_tile, frag0, frag1);
    };

    if constexpr (bits == 8)
    {
        auto load_tile = [&](int k_tile, uint32_t& previous, uint32_t& current, uint32_t& next)
        {
            const uint16_t* block_ptr = B_base + k_tile * b_block_stride_k;
            const uint32_t* words = (const uint32_t*) block_ptr;
            const int word = lane << 1;
            previous = __ldcs(words + ((word + 63) & 63));
            current = __ldcs(words + word);
            next = __ldcs(words + word + 1);
        };

        if (k_tile_start < k_tile_end)
        {
            uint32_t previous, current, next;
            load_tile(k_tile_start, previous, current, next);
            for (int k_tile = k_tile_start; k_tile < k_tile_end; ++k_tile)
            {
                uint32_t next_previous = 0;
                uint32_t next_current = 0;
                uint32_t next_next = 0;
                if (k_tile + 1 < k_tile_end)
                    load_tile(k_tile + 1, next_previous, next_current, next_next);

                FragB frag0, frag1;
                dq8_aligned_8bits_regs<cb>(previous, current, next, frag0, frag1);
                accumulate_tile(k_tile, frag0, frag1);
                previous = next_previous;
                current = next_current;
                next = next_next;
            }
        }
        if (k_extra >= 0)
        {
            uint32_t previous, current, next;
            load_tile(k_extra, previous, current, next);
            FragB frag0, frag1;
            dq8_aligned_8bits_regs<cb>(previous, current, next, frag0, frag1);
            accumulate_tile(k_extra, frag0, frag1);
        }
    }
    else
    {
        for (int k_tile = k_tile_start; k_tile < k_tile_end; ++k_tile)
            process_tile(k_tile);
        if (k_extra >= 0)
            process_tile(k_extra);
    }

    // Intra-warp reduction: lanes {4q..4q+3} hold partial sums for the same
    // (n-local c0, n-local c0+8). Add them with a 2-step shuffle-xor (offset 1, 2).
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 1, 32);
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 2, 32);
    acc8 += __shfl_xor_sync(0xffffffff, acc8, 1, 32);
    acc8 += __shfl_xor_sync(0xffffffff, acc8, 2, 32);
    // Now lane (4q + 0) holds the full sum for n-local q and n-local q+8.

    // Cross-warp reduction via shared memory.
    // Each of the 8 "active" lanes (lane % 4 == 0) writes 2 partial sums.
    __shared__ float reduce[SPLIT_K][16];   // [warp][n-local 0..15]
    if ((lane & 3) == 0)
    {
        reduce[warp][c0]     = acc0;
        reduce[warp][c0 + 8] = acc8;
    }
    __syncthreads();

    // Warp 0 writes the final 16 output values. 8 lanes, 2 values each.
    if (warp == 0 && (lane & 3) == 0)
    {
        const int n0 = n_base + c0;
        const int n1 = n_base + c0 + 8;
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < SPLIT_K; ++w)
        {
            sum0 += reduce[w][c0];
            sum1 += reduce[w][c0 + 8];
        }
        if (c0 < 16 && n0 < size_n)
        {
            if constexpr (c_fp32)
            {
                ((float*)C)[n0] = sum0;
                if (n1 < size_n) ((float*)C)[n1] = sum1;
            }
            else
            {
                ((half*)C)[n0] = __float2half(sum0);
                if (n1 < size_n) ((half*)C)[n1] = __float2half(sum1);
            }
        }
    }
}

template <bool c_fp32, int cb, int SPLIT_K>
__device__ __forceinline__ void exl3_gemv_m2_inner
(
    const half* __restrict__ A,
    const uint16_t* __restrict__ B,
    void* __restrict__ C,
    int size_k,
    int size_n,
    float* __restrict__ reduce
)
{
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tile_n = blockIdx.x;

    const int tiles_k = size_k / 16;
    const int tiles_n = size_n / 16;
    const int tiles_per_warp = tiles_k / SPLIT_K;
    const int k_tile_start = warp * tiles_per_warp;
    const int remainder = tiles_k - tiles_per_warp * SPLIT_K;
    const int extra_start = SPLIT_K * tiles_per_warp;
    const int k_tile_end = k_tile_start + tiles_per_warp;
    int k_extra = -1;
    if (remainder > 0)
    {
        int rem_idx = warp - (SPLIT_K - remainder);
        if (rem_idx >= 0) k_extra = extra_start + rem_idx;
    }

    const int r0 = (lane % 4) * 2;
    const int c0 = lane / 4;
    const int n_base = tile_n * 16;

    float acc00 = 0.0f;
    float acc08 = 0.0f;
    float acc10 = 0.0f;
    float acc18 = 0.0f;

    constexpr int b_block_stride_n = 8 * 16;
    const int b_block_stride_k = b_block_stride_n * tiles_n;
    const uint16_t* B_base = B + tile_n * b_block_stride_n;

    auto accumulate_tile = [&](int k_tile, FragB& frag0, FragB& frag1)
    {
        const int k_base = k_tile * 16 + r0;
        float2 x001 = __half22float2(*(const half2*) (A + k_base));
        float2 x089 = __half22float2(*(const half2*) (A + k_base + 8));
        float2 x101 = __half22float2(*(const half2*) (A + size_k + k_base));
        float2 x189 = __half22float2(*(const half2*) (A + size_k + k_base + 8));
        float2 f01 = __half22float2(frag0[0]);
        float2 f89 = __half22float2(frag0[1]);
        float2 g01 = __half22float2(frag1[0]);
        float2 g89 = __half22float2(frag1[1]);

        acc00 = fmaf(f01.x, x001.x, acc00);
        acc00 = fmaf(f01.y, x001.y, acc00);
        acc00 = fmaf(f89.x, x089.x, acc00);
        acc00 = fmaf(f89.y, x089.y, acc00);
        acc08 = fmaf(g01.x, x001.x, acc08);
        acc08 = fmaf(g01.y, x001.y, acc08);
        acc08 = fmaf(g89.x, x089.x, acc08);
        acc08 = fmaf(g89.y, x089.y, acc08);

        acc10 = fmaf(f01.x, x101.x, acc10);
        acc10 = fmaf(f01.y, x101.y, acc10);
        acc10 = fmaf(f89.x, x189.x, acc10);
        acc10 = fmaf(f89.y, x189.y, acc10);
        acc18 = fmaf(g01.x, x101.x, acc18);
        acc18 = fmaf(g01.y, x101.y, acc18);
        acc18 = fmaf(g89.x, x189.x, acc18);
        acc18 = fmaf(g89.y, x189.y, acc18);
    };

    auto load_tile = [&](int k_tile, uint32_t& previous, uint32_t& current, uint32_t& next)
    {
        const uint32_t* words = (const uint32_t*)
            (B_base + k_tile * b_block_stride_k);
        const int word = lane << 1;
        previous = __ldcs(words + ((word + 63) & 63));
        current = __ldcs(words + word);
        next = __ldcs(words + word + 1);
    };

    if (k_tile_start < k_tile_end)
    {
        uint32_t previous, current, next;
        load_tile(k_tile_start, previous, current, next);
        for (int k_tile = k_tile_start; k_tile < k_tile_end; ++k_tile)
        {
            uint32_t next_previous = 0;
            uint32_t next_current = 0;
            uint32_t next_next = 0;
            if (k_tile + 1 < k_tile_end)
                load_tile(k_tile + 1, next_previous, next_current, next_next);

            FragB frag0, frag1;
            dq8_aligned_8bits_regs<cb>(previous, current, next, frag0, frag1);
            accumulate_tile(k_tile, frag0, frag1);
            previous = next_previous;
            current = next_current;
            next = next_next;
        }
    }
    if (k_extra >= 0)
    {
        uint32_t previous, current, next;
        load_tile(k_extra, previous, current, next);
        FragB frag0, frag1;
        dq8_aligned_8bits_regs<cb>(previous, current, next, frag0, frag1);
        accumulate_tile(k_extra, frag0, frag1);
    }

    acc00 += __shfl_xor_sync(0xffffffff, acc00, 1, 32);
    acc00 += __shfl_xor_sync(0xffffffff, acc00, 2, 32);
    acc08 += __shfl_xor_sync(0xffffffff, acc08, 1, 32);
    acc08 += __shfl_xor_sync(0xffffffff, acc08, 2, 32);
    acc10 += __shfl_xor_sync(0xffffffff, acc10, 1, 32);
    acc10 += __shfl_xor_sync(0xffffffff, acc10, 2, 32);
    acc18 += __shfl_xor_sync(0xffffffff, acc18, 1, 32);
    acc18 += __shfl_xor_sync(0xffffffff, acc18, 2, 32);

    if ((lane & 3) == 0)
    {
        reduce[(warp * 2) * 16 + c0] = acc00;
        reduce[(warp * 2) * 16 + c0 + 8] = acc08;
        reduce[(warp * 2 + 1) * 16 + c0] = acc10;
        reduce[(warp * 2 + 1) * 16 + c0 + 8] = acc18;
    }
    __syncthreads();

    if (warp == 0 && (lane & 3) == 0)
    {
        const int n0 = n_base + c0;
        const int n1 = n_base + c0 + 8;
        float sum00 = 0.0f;
        float sum08 = 0.0f;
        float sum10 = 0.0f;
        float sum18 = 0.0f;
        #pragma unroll
        for (int w = 0; w < SPLIT_K; ++w)
        {
            sum00 += reduce[(w * 2) * 16 + c0];
            sum08 += reduce[(w * 2) * 16 + c0 + 8];
            sum10 += reduce[(w * 2 + 1) * 16 + c0];
            sum18 += reduce[(w * 2 + 1) * 16 + c0 + 8];
        }
        if constexpr (c_fp32)
        {
            float* output = (float*) C;
            output[n0] = sum00;
            output[n1] = sum08;
            output[size_n + n0] = sum10;
            output[size_n + n1] = sum18;
        }
        else
        {
            half* output = (half*) C;
            output[n0] = __float2half(sum00);
            output[n1] = __float2half(sum08);
            output[size_n + n0] = __float2half(sum10);
            output[size_n + n1] = __float2half(sum18);
        }
    }
}

template <bool c_fp32, int cb, int SPLIT_K>
__global__
__launch_bounds__(32 * SPLIT_K, 2)
void exl3_gemv_m2_kernel
(
    const half* __restrict__ A,
    const uint16_t* __restrict__ B,
    void* __restrict__ C,
    const int __grid_constant__ size_k,
    const int __grid_constant__ size_n
)
{
    __shared__ float reduce[SPLIT_K][2][16];
    exl3_gemv_m2_inner<c_fp32, cb, SPLIT_K>
    (
        A,
        B,
        C,
        size_k,
        size_n,
        &reduce[0][0][0]
    );
}

template <int bits, bool c_fp32, int cb, int SPLIT_K>
__device__ __forceinline__ void exl3_gemv_m3_inner
(
    const half* __restrict__ A,
    const uint16_t* __restrict__ B,
    void* __restrict__ C,
    int size_k,
    int size_n,
    float* __restrict__ reduce
)
{
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tile_n = blockIdx.x;

    const int tiles_k = size_k / 16;
    const int tiles_n = size_n / 16;
    const int tiles_per_warp = tiles_k / SPLIT_K;
    const int k_tile_start = warp * tiles_per_warp;
    const int remainder = tiles_k - tiles_per_warp * SPLIT_K;
    const int extra_start = SPLIT_K * tiles_per_warp;
    const int k_tile_end = k_tile_start + tiles_per_warp;
    int k_extra = -1;
    if (remainder > 0)
    {
        int rem_idx = warp - (SPLIT_K - remainder);
        if (rem_idx >= 0) k_extra = extra_start + rem_idx;
    }

    const int r0 = (lane % 4) * 2;
    const int c0 = lane / 4;
    const int n_base = tile_n * 16;

    float acc00 = 0.0f;
    float acc08 = 0.0f;
    float acc10 = 0.0f;
    float acc18 = 0.0f;
    float acc20 = 0.0f;
    float acc28 = 0.0f;

    constexpr int block_bytes = bits * 32;
    constexpr int b_block_stride_n = block_bytes / 2;
    const int b_block_stride_k = b_block_stride_n * tiles_n;
    const uint16_t* B_base = B + tile_n * b_block_stride_n;

    auto accumulate_tile = [&](int k_tile, FragB& frag0, FragB& frag1)
    {
        const int k_base = k_tile * 16 + r0;
        float2 x001 = __half22float2(*(const half2*) (A + k_base));
        float2 x089 = __half22float2(*(const half2*) (A + k_base + 8));
        float2 x101 = __half22float2(*(const half2*) (A + size_k + k_base));
        float2 x189 = __half22float2(*(const half2*) (A + size_k + k_base + 8));
        float2 x201 = __half22float2(*(const half2*) (A + 2 * size_k + k_base));
        float2 x289 = __half22float2(*(const half2*) (A + 2 * size_k + k_base + 8));
        float2 f01 = __half22float2(frag0[0]);
        float2 f89 = __half22float2(frag0[1]);
        float2 g01 = __half22float2(frag1[0]);
        float2 g89 = __half22float2(frag1[1]);

        acc00 = fmaf(f01.x, x001.x, acc00);
        acc00 = fmaf(f01.y, x001.y, acc00);
        acc00 = fmaf(f89.x, x089.x, acc00);
        acc00 = fmaf(f89.y, x089.y, acc00);
        acc08 = fmaf(g01.x, x001.x, acc08);
        acc08 = fmaf(g01.y, x001.y, acc08);
        acc08 = fmaf(g89.x, x089.x, acc08);
        acc08 = fmaf(g89.y, x089.y, acc08);

        acc10 = fmaf(f01.x, x101.x, acc10);
        acc10 = fmaf(f01.y, x101.y, acc10);
        acc10 = fmaf(f89.x, x189.x, acc10);
        acc10 = fmaf(f89.y, x189.y, acc10);
        acc18 = fmaf(g01.x, x101.x, acc18);
        acc18 = fmaf(g01.y, x101.y, acc18);
        acc18 = fmaf(g89.x, x189.x, acc18);
        acc18 = fmaf(g89.y, x189.y, acc18);

        acc20 = fmaf(f01.x, x201.x, acc20);
        acc20 = fmaf(f01.y, x201.y, acc20);
        acc20 = fmaf(f89.x, x289.x, acc20);
        acc20 = fmaf(f89.y, x289.y, acc20);
        acc28 = fmaf(g01.x, x201.x, acc28);
        acc28 = fmaf(g01.y, x201.y, acc28);
        acc28 = fmaf(g89.x, x289.x, acc28);
        acc28 = fmaf(g89.y, x289.y, acc28);
    };

    auto process_tile = [&](int k_tile)
    {
        const uint16_t* block_ptr = B_base + k_tile * b_block_stride_k;
        FragB frag0, frag1;
        dq_dispatch<bits, cb>((const uint32_t*) block_ptr, lane * 8, frag0, frag1);
        accumulate_tile(k_tile, frag0, frag1);
    };

    if constexpr (bits == 8)
    {
        auto load_tile = [&](int k_tile, uint32_t& previous, uint32_t& current, uint32_t& next)
        {
            const uint32_t* words = (const uint32_t*)
                (B_base + k_tile * b_block_stride_k);
            const int word = lane << 1;
            previous = __ldcs(words + ((word + 63) & 63));
            current = __ldcs(words + word);
            next = __ldcs(words + word + 1);
        };

        if (k_tile_start < k_tile_end)
        {
            uint32_t previous, current, next;
            load_tile(k_tile_start, previous, current, next);
            for (int k_tile = k_tile_start; k_tile < k_tile_end; ++k_tile)
            {
                uint32_t next_previous = 0;
                uint32_t next_current = 0;
                uint32_t next_next = 0;
                if (k_tile + 1 < k_tile_end)
                    load_tile(k_tile + 1, next_previous, next_current, next_next);

                FragB frag0, frag1;
                dq8_aligned_8bits_regs<cb>(previous, current, next, frag0, frag1);
                accumulate_tile(k_tile, frag0, frag1);
                previous = next_previous;
                current = next_current;
                next = next_next;
            }
        }
        if (k_extra >= 0)
        {
            uint32_t previous, current, next;
            load_tile(k_extra, previous, current, next);
            FragB frag0, frag1;
            dq8_aligned_8bits_regs<cb>(previous, current, next, frag0, frag1);
            accumulate_tile(k_extra, frag0, frag1);
        }
    }
    else
    {
        for (int k_tile = k_tile_start; k_tile < k_tile_end; ++k_tile)
            process_tile(k_tile);
        if (k_extra >= 0)
            process_tile(k_extra);
    }

    acc00 += __shfl_xor_sync(0xffffffff, acc00, 1, 32);
    acc00 += __shfl_xor_sync(0xffffffff, acc00, 2, 32);
    acc08 += __shfl_xor_sync(0xffffffff, acc08, 1, 32);
    acc08 += __shfl_xor_sync(0xffffffff, acc08, 2, 32);
    acc10 += __shfl_xor_sync(0xffffffff, acc10, 1, 32);
    acc10 += __shfl_xor_sync(0xffffffff, acc10, 2, 32);
    acc18 += __shfl_xor_sync(0xffffffff, acc18, 1, 32);
    acc18 += __shfl_xor_sync(0xffffffff, acc18, 2, 32);
    acc20 += __shfl_xor_sync(0xffffffff, acc20, 1, 32);
    acc20 += __shfl_xor_sync(0xffffffff, acc20, 2, 32);
    acc28 += __shfl_xor_sync(0xffffffff, acc28, 1, 32);
    acc28 += __shfl_xor_sync(0xffffffff, acc28, 2, 32);

    if ((lane & 3) == 0)
    {
        reduce[(warp * 3) * 16 + c0] = acc00;
        reduce[(warp * 3) * 16 + c0 + 8] = acc08;
        reduce[(warp * 3 + 1) * 16 + c0] = acc10;
        reduce[(warp * 3 + 1) * 16 + c0 + 8] = acc18;
        reduce[(warp * 3 + 2) * 16 + c0] = acc20;
        reduce[(warp * 3 + 2) * 16 + c0 + 8] = acc28;
    }
    __syncthreads();

    if (warp == 0 && (lane & 3) == 0)
    {
        const int n0 = n_base + c0;
        const int n1 = n_base + c0 + 8;
        float sum00 = 0.0f;
        float sum08 = 0.0f;
        float sum10 = 0.0f;
        float sum18 = 0.0f;
        float sum20 = 0.0f;
        float sum28 = 0.0f;
        #pragma unroll
        for (int w = 0; w < SPLIT_K; ++w)
        {
            sum00 += reduce[(w * 3) * 16 + c0];
            sum08 += reduce[(w * 3) * 16 + c0 + 8];
            sum10 += reduce[(w * 3 + 1) * 16 + c0];
            sum18 += reduce[(w * 3 + 1) * 16 + c0 + 8];
            sum20 += reduce[(w * 3 + 2) * 16 + c0];
            sum28 += reduce[(w * 3 + 2) * 16 + c0 + 8];
        }
        if constexpr (c_fp32)
        {
            float* output = (float*) C;
            output[n0] = sum00;
            output[n1] = sum08;
            output[size_n + n0] = sum10;
            output[size_n + n1] = sum18;
            output[2 * size_n + n0] = sum20;
            output[2 * size_n + n1] = sum28;
        }
        else
        {
            half* output = (half*) C;
            output[n0] = __float2half(sum00);
            output[n1] = __float2half(sum08);
            output[size_n + n0] = __float2half(sum10);
            output[size_n + n1] = __float2half(sum18);
            output[2 * size_n + n0] = __float2half(sum20);
            output[2 * size_n + n1] = __float2half(sum28);
        }
    }
}

template <int bits, bool c_fp32, int cb, int SPLIT_K>
__global__
__launch_bounds__(32 * SPLIT_K, 1)
void exl3_gemv_m3_kernel
(
    const half* __restrict__ A,
    const uint16_t* __restrict__ B,
    void* __restrict__ C,
    const int __grid_constant__ size_k,
    const int __grid_constant__ size_n
)
{
    __shared__ float reduce[SPLIT_K][3][16];
    exl3_gemv_m3_inner<bits, c_fp32, cb, SPLIT_K>
    (
        A,
        B,
        C,
        size_k,
        size_n,
        &reduce[0][0][0]
    );
}

// =============================================================================
// F2 Track B Phase 3: batched pointer-list GEMV kernels for routed MoE experts.
//
// These four kernels replace the cooperative exl3_mgemm_gr calls in
// BC_BlockSparseMLP::run_bsz1_gr (gate/up/down) when EXL3_GEMV_BSZ1=1. They use
// the same scalar-FMA GEMV math as exl3_gemv_kernel above, plus a third grid
// dimension (blockIdx.z = expert slot) for free expert parallelism. The expert
// indices are read on-device (graph-safe — no host readback).
//
// Semantics (mirror exl3_mgemm_gr):
//   gate/up: A is [1, K] (bszm_in==1, same row for every slot); C is [S, N].
//   down:    A is [S, K] (bszm_in==S, per-slot input); C is [S, N], then the
//            weighted reduce kernel sums valid rows into C[0].
//   indices: device int64 array [bszm]; entry j selects B_list[indices[j]].
//            Slots with indices outside [min_index, max_index) are skipped.
// =============================================================================

#include "hadamard_inner.cuh"

// Stage 1: batched input Hadamard.
// grid = (1, K/128, num_slots), block = (32,)
// blockIdx.z = slot, blockIdx.y = 128-element K-chunk.
// Applies suh_list[idx-min] pre-scale + 128-Hadamard, writing A_had[slot].
template <bool c_fp32>
__global__
void exl3_gemv_mgemm_input_had_kernel
(
    const half* __restrict__  A,            // [bszm_in, K] — gate/up: [1,K]; down: [S,K]
    half* __restrict__        A_had,        // [num_slots, K]
    const uintptr_t* __restrict__ suh_list, // [num_experts] pointer list
    const int64_t* __restrict__ indices,    // [bszm] device expert ids
    int K,
    int bszm_in,                            // 1 for gate/up, num_slots for down
    int min_index,
    int max_index
)
{
    const int slot = blockIdx.z;
    const half* A_slot = (bszm_in == 1) ? A : A + slot * K;
    half* A_had_slot = A_had + slot * K;

    const half* scale = nullptr;
    if (indices)
    {
        int idx = (int) indices[slot];
        if (idx < min_index || idx >= max_index) return;
        scale = (const half*) suh_list[idx - min_index];
    }
    const half* input_ptr = A_slot + blockIdx.y * 128;
    half* output_ptr = A_had_slot + blockIdx.y * 128;
    had_hf_r_128_inner<true, false>(input_ptr, output_ptr, scale, 0.088388347648f);
}

__global__
void exl3_gemv_mgemm_input_had_m2_kernel
(
    const half* __restrict__  A,            // [bszm_in, 2, K]
    half* __restrict__        A_had,        // [num_slots, 2, K]
    const uintptr_t* __restrict__ suh_list,
    const int64_t* __restrict__ indices,
    int K,
    int bszm_in,
    int min_index,
    int max_index
)
{
    const int slot = blockIdx.z;
    const int input_slot = bszm_in == 1 ? 0 : slot;
    const half* A_slot = A + input_slot * 2 * K;
    half* A_had_slot = A_had + slot * 2 * K;

    const half* scale = nullptr;
    if (indices)
    {
        int idx = (int) indices[slot];
        if (idx < min_index || idx >= max_index) return;
        scale = (const half*) suh_list[idx - min_index];
    }
    const int offset = blockIdx.y * 128;
    had_hf_r_128_inner<true, false>
    (
        A_slot + offset,
        A_had_slot + offset,
        scale,
        0.088388347648f
    );
    had_hf_r_128_inner<true, false>
    (
        A_slot + K + offset,
        A_had_slot + K + offset,
        scale,
        0.088388347648f
    );
}

// Stage 2: batched scalar GEMV.
// grid = (N/16, 1, num_slots), block = (32, SPLIT_K).
// blockIdx.z = slot, blockIdx.x = N-tile, threadIdx = (lane, warp).
// Reads indices[slot] on-device, derefs B_list, does scalar FMA GEMV.
template <int bits, bool c_fp32, int cb, int SPLIT_K>
__global__
__launch_bounds__(32 * SPLIT_K, 2)
void exl3_gemv_mgemm_kernel
(
    const half* __restrict__  A_had,        // [num_slots, K] (already Hadamard'd)
    const uintptr_t* __restrict__ B_list,   // [num_experts] pointer list to trellis
    void* __restrict__        C,            // [num_slots, N]
    const int64_t* __restrict__ indices,    // [bszm] device expert ids
    int K,
    int N,
    int num_slots,
    int min_index,
    int max_index
)
{
    const int slot = blockIdx.z;
    int mat_index = indices ? (int) indices[slot] : slot;
    if (mat_index < min_index || mat_index >= max_index)
    {
        // Leave C[slot] untouched (output Hadamard also skips via indices check).
        return;
    }
    const uint16_t* B = (const uint16_t*) B_list[mat_index - min_index];
    if (!B) return;

    const half* A = A_had + slot * K;
    void* C_slot = (c_fp32)
        ? (void*) (((float*) C) + slot * N)
        : (void*) (((half*)  C) + slot * N);

    // ---- identical math to exl3_gemv_kernel (begin) ----
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tile_n = blockIdx.x;

    const int tiles_k = K / 16;
    const int tiles_n = N / 16;

    const int tiles_per_warp = tiles_k / SPLIT_K;
    const int k_tile_start = warp * tiles_per_warp;
    const int remainder = tiles_k - tiles_per_warp * SPLIT_K;
    const int extra_start = SPLIT_K * tiles_per_warp;
    int k_tile_end = k_tile_start + tiles_per_warp;
    int k_extra = -1;
    if (remainder > 0)
    {
        int rem_idx = warp - (SPLIT_K - remainder);
        if (rem_idx >= 0) k_extra = extra_start + rem_idx;
    }

    const int r0 = (lane % 4) * 2;
    const int c0 = lane / 4;
    const int n_base = tile_n * 16;

    float acc0 = 0.0f;
    float acc8 = 0.0f;

    const int block_bytes = bits * 32;
    const int b_block_stride_n = block_bytes / 2;
    const int b_block_stride_k = b_block_stride_n * tiles_n;

    const uint16_t* B_base = B + tile_n * b_block_stride_n;

    auto accumulate_tile = [&](int k_tile, FragB& frag0, FragB& frag1)
    {
        const int k_base = k_tile * 16;
        const half* x = A;
        half2 x01 = *(half2*)(x + k_base + r0);
        half2 x89 = *(half2*)(x + k_base + r0 + 8);

        float2 f01 = __half22float2(frag0[0]);
        float2 f89 = __half22float2(frag0[1]);
        float2 x01f = __half22float2(x01);
        float2 x89f = __half22float2(x89);

        acc0 = fmaf(f01.x, x01f.x, acc0);
        acc0 = fmaf(f01.y, x01f.y, acc0);
        acc0 = fmaf(f89.x, x89f.x, acc0);
        acc0 = fmaf(f89.y, x89f.y, acc0);

        float2 g01 = __half22float2(frag1[0]);
        float2 g89 = __half22float2(frag1[1]);
        acc8 = fmaf(g01.x, x01f.x, acc8);
        acc8 = fmaf(g01.y, x01f.y, acc8);
        acc8 = fmaf(g89.x, x89f.x, acc8);
        acc8 = fmaf(g89.y, x89f.y, acc8);
    };

    auto process_tile = [&](int k_tile)
    {
        const uint16_t* block_ptr = B_base + k_tile * b_block_stride_k;
        FragB frag0, frag1;
        dq_dispatch<bits, cb>((const uint32_t*)block_ptr, lane * 8, frag0, frag1);
        accumulate_tile(k_tile, frag0, frag1);
    };

    if constexpr (bits == 8)
    {
        auto load_tile = [&](int k_tile, uint32_t& previous, uint32_t& current, uint32_t& next)
        {
            const uint16_t* block_ptr = B_base + k_tile * b_block_stride_k;
            const uint32_t* words = (const uint32_t*) block_ptr;
            const int word = lane << 1;
            previous = __ldcs(words + ((word + 63) & 63));
            current = __ldcs(words + word);
            next = __ldcs(words + word + 1);
        };

        if (k_tile_start < k_tile_end)
        {
            uint32_t previous, current, next;
            load_tile(k_tile_start, previous, current, next);
            for (int k_tile = k_tile_start; k_tile < k_tile_end; ++k_tile)
            {
                uint32_t next_previous = 0;
                uint32_t next_current = 0;
                uint32_t next_next = 0;
                if (k_tile + 1 < k_tile_end)
                    load_tile(k_tile + 1, next_previous, next_current, next_next);

                FragB frag0, frag1;
                dq8_aligned_8bits_regs<cb>(previous, current, next, frag0, frag1);
                accumulate_tile(k_tile, frag0, frag1);
                previous = next_previous;
                current = next_current;
                next = next_next;
            }
        }
        if (k_extra >= 0)
        {
            uint32_t previous, current, next;
            load_tile(k_extra, previous, current, next);
            FragB frag0, frag1;
            dq8_aligned_8bits_regs<cb>(previous, current, next, frag0, frag1);
            accumulate_tile(k_extra, frag0, frag1);
        }
    }
    else
    {
        for (int k_tile = k_tile_start; k_tile < k_tile_end; ++k_tile)
            process_tile(k_tile);
        if (k_extra >= 0)
            process_tile(k_extra);
    }

    acc0 += __shfl_xor_sync(0xffffffff, acc0, 1, 32);
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 2, 32);
    acc8 += __shfl_xor_sync(0xffffffff, acc8, 1, 32);
    acc8 += __shfl_xor_sync(0xffffffff, acc8, 2, 32);

    __shared__ float reduce[SPLIT_K][16];
    if ((lane & 3) == 0)
    {
        reduce[warp][c0]     = acc0;
        reduce[warp][c0 + 8] = acc8;
    }
    __syncthreads();

    if (warp == 0 && (lane & 3) == 0)
    {
        const int n0 = n_base + c0;
        const int n1 = n_base + c0 + 8;
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < SPLIT_K; ++w)
        {
            sum0 += reduce[w][c0];
            sum1 += reduce[w][c0 + 8];
        }
        if (c0 < 16 && n0 < N)
        {
            if constexpr (c_fp32)
            {
                ((float*) C_slot)[n0] = sum0;
                if (n1 < N) ((float*) C_slot)[n1] = sum1;
            }
            else
            {
                ((half*) C_slot)[n0] = __float2half(sum0);
                if (n1 < N) ((half*) C_slot)[n1] = __float2half(sum1);
            }
        }
    }
    // ---- identical math to exl3_gemv_kernel (end) ----
}

template <bool c_fp32, int cb, int SPLIT_K>
__global__
__launch_bounds__(32 * SPLIT_K, 2)
void exl3_gemv_mgemm_m2_kernel
(
    const half* __restrict__  A_had,        // [num_slots, 2, K]
    const uintptr_t* __restrict__ B_list,
    void* __restrict__        C,            // [num_slots, 2, N]
    const int64_t* __restrict__ indices,
    int K,
    int N,
    int num_slots,
    int min_index,
    int max_index
)
{
    const int slot = blockIdx.z;
    int mat_index = indices ? (int) indices[slot] : slot;
    if (mat_index < min_index || mat_index >= max_index) return;
    const uint16_t* B = (const uint16_t*) B_list[mat_index - min_index];
    if (!B) return;

    const half* A_slot = A_had + slot * 2 * K;
    void* C_slot = c_fp32
        ? (void*) (((float*) C) + slot * 2 * N)
        : (void*) (((half*) C) + slot * 2 * N);
    __shared__ float reduce[SPLIT_K][2][16];
    exl3_gemv_m2_inner<c_fp32, cb, SPLIT_K>
    (
        A_slot,
        B,
        C_slot,
        K,
        N,
        &reduce[0][0][0]
    );
}

// Stage 3: batched output Hadamard.
// grid = (1, N/128, num_slots), block = (32,)
// blockIdx.z = slot, blockIdx.y = 128-element N-chunk.
// Applies 128-Hadamard + svh_list[idx-min] post-scale (× routing weight if any),
// in-place on C[slot].
template <bool c_fp32>
__global__
void exl3_gemv_mgemm_output_had_kernel
(
    void* __restrict__        C,            // [num_slots, N]
    const uintptr_t* __restrict__ svh_list, // [num_experts] pointer list
    const int64_t* __restrict__ indices,    // [bszm] device expert ids
    const half* __restrict__  weights,      // [bszm] routing weights, or nullptr
    int N,
    int min_index,
    int max_index
)
{
    const int slot = blockIdx.z;
    int mat_index = indices ? (int) indices[slot] : slot;
    if (mat_index < min_index || mat_index >= max_index) return;
    const half* scale = (const half*) svh_list[mat_index - min_index];

    float rscale = 0.088388347648f;
    if (weights) rscale *= __half2float(weights[slot]);

    if constexpr (c_fp32)
    {
        float* C_slot = ((float*) C) + slot * N;
        had_ff_r_128_inner<false, true>
        (
            C_slot + blockIdx.y * 128,
            C_slot + blockIdx.y * 128,
            scale,
            rscale
        );
    }
    else
    {
        half* C_slot = ((half*) C) + slot * N;
        had_hf_r_128_inner<false, true>
        (
            C_slot + blockIdx.y * 128,
            C_slot + blockIdx.y * 128,
            scale,
            rscale
        );
    }
}

template <bool c_fp32>
__global__
void exl3_gemv_mgemm_output_had_m2_kernel
(
    void* __restrict__        C,            // [num_slots, 2, N]
    const uintptr_t* __restrict__ svh_list,
    const int64_t* __restrict__ indices,
    int N,
    int min_index,
    int max_index
)
{
    const int slot = blockIdx.z;
    int mat_index = indices ? (int) indices[slot] : slot;
    if (mat_index < min_index || mat_index >= max_index) return;
    const half* scale = (const half*) svh_list[mat_index - min_index];
    const int offset = blockIdx.y * 128;

    if constexpr (c_fp32)
    {
        float* C_slot = ((float*) C) + slot * 2 * N;
        had_ff_r_128_inner<false, true>
        (
            C_slot + offset,
            C_slot + offset,
            scale,
            0.088388347648f
        );
        had_ff_r_128_inner<false, true>
        (
            C_slot + N + offset,
            C_slot + N + offset,
            scale,
            0.088388347648f
        );
    }
    else
    {
        half* C_slot = ((half*) C) + slot * 2 * N;
        had_hf_r_128_inner<false, true>
        (
            C_slot + offset,
            C_slot + offset,
            scale,
            0.088388347648f
        );
        had_hf_r_128_inner<false, true>
        (
            C_slot + N + offset,
            C_slot + N + offset,
            scale,
            0.088388347648f
        );
    }
}

// Stage 4: weighted reduce (down projection only).
// grid = (N/32,), block = (32,)
// Sums valid (in-range) C[slot] rows into C[0]. C is [num_slots, N].
// For gate/up this kernel is not launched.
template <bool c_fp32>
__global__
void exl3_gemv_mgemm_reduce_kernel
(
    void* __restrict__        C,            // [num_slots, N]
    const int64_t* __restrict__ indices,    // [num_slots] device expert ids
    int N,
    int num_slots,
    int min_index,
    int max_index
)
{
    const int n = blockIdx.x * 32 + threadIdx.x;
    if (n >= N) return;

    if constexpr (c_fp32)
    {
        float* Cb = (float*) C;
        float sum = 0.0f;
        for (int j = 0; j < num_slots; ++j)
        {
            int idx = indices ? (int) indices[j] : j;
            if (idx < min_index || idx >= max_index) continue;
            sum += Cb[j * N + n];
        }
        Cb[n] = sum;
    }
    else
    {
        half* Cb = (half*) C;
        half sum = __float2half(0.0f);
        for (int j = 0; j < num_slots; ++j)
        {
            int idx = indices ? (int) indices[j] : j;
            if (idx < min_index || idx >= max_index) continue;
            sum = __hadd(sum, Cb[j * N + n]);
        }
        Cb[n] = sum;
    }
}

// Grouped small-S variant for MTP target-verify. Each token owns a contiguous
// group of expert slots in row-major flattened selected_experts.
template <bool c_fp32>
__global__
void exl3_gemv_mgemm_input_had_grouped_kernel
(
    const half* __restrict__  A,            // gate/up: [num_tokens, K]; down: [num_slots, K]
    half* __restrict__        A_had,        // [num_slots, K]
    const uintptr_t* __restrict__ suh_list,
    const int64_t* __restrict__ indices,    // [num_slots] flattened [num_tokens, slots_per_token]
    int K,
    int slots_per_token,
    bool input_per_token,
    int min_index,
    int max_index
)
{
    const int slot = blockIdx.z;
    const int input_slot = input_per_token ? slot / slots_per_token : slot;
    const half* A_slot = A + input_slot * K;
    half* A_had_slot = A_had + slot * K;

    const half* scale = nullptr;
    if (indices)
    {
        int idx = (int) indices[slot];
        if (idx < min_index || idx >= max_index) return;
        scale = (const half*) suh_list[idx - min_index];
    }
    const half* input_ptr = A_slot + blockIdx.y * 128;
    half* output_ptr = A_had_slot + blockIdx.y * 128;
    had_hf_r_128_inner<true, false>(input_ptr, output_ptr, scale, 0.088388347648f);
}

template <bool c_fp32>
__global__
void exl3_gemv_mgemm_grouped_reduce_kernel
(
    void* __restrict__        C,            // [num_tokens * slots_per_token, N]
    const int64_t* __restrict__ indices,    // flattened [num_tokens, slots_per_token]
    int N,
    int slots_per_token,
    int min_index,
    int max_index
)
{
    const int n = blockIdx.x * 32 + threadIdx.x;
    const int token = blockIdx.y;
    if (n >= N) return;

    const int base = token * slots_per_token;
    if constexpr (c_fp32)
    {
        float* Cb = (float*) C;
        float sum = 0.0f;
        for (int j = 0; j < slots_per_token; ++j)
        {
            int idx = indices ? (int) indices[base + j] : base + j;
            if (idx < min_index || idx >= max_index) continue;
            sum += Cb[(base + j) * N + n];
        }
        Cb[base * N + n] = sum;
    }
    else
    {
        half* Cb = (half*) C;
        half sum = __float2half(0.0f);
        for (int j = 0; j < slots_per_token; ++j)
        {
            int idx = indices ? (int) indices[base + j] : base + j;
            if (idx < min_index || idx >= max_index) continue;
            sum = __hadd(sum, Cb[(base + j) * N + n]);
        }
        Cb[base * N + n] = sum;
    }
}
