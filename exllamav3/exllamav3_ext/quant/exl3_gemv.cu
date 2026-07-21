#include <cuda_fp16.h>
#include "exl3_gemv.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include "../util.h"
#include "../util.cuh"
#include "exl3_gemv_kernel.cuh"
#include "exl3_kernel_map.cuh"
#include "exl3_devctx.cuh"
#include "hadamard.cuh"

#include <ATen/Tensor.h>
#include <cstdlib>

namespace
{

template <int bits, bool c_fp32, int cb, int SPLIT_K>
void launch_exl3_gemv_kernel
(
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    int size_k,
    int size_n,
    dim3 blocks,
    dim3 threads,
    cudaStream_t stream,
    Graph* graph
)
{
    exl3_gemv_kernel<bits, c_fp32, cb, SPLIT_K><<<blocks, threads, 0, stream>>>
    (
        A_ptr,
        B_ptr,
        C_ptr,
        size_k,
        size_n
    );
    // Register graph params so the BC graph machinery can update A/B/C pointers
    // at replay. Uses the same GP_gemm_* IDs as exl3_gemm_gr so existing launch
    // args (PPTR(GP_gemm_C, ...)) match. Kernel arg offsets: A=0, B=1, C=2.
    if (graph)
    {
        graph->record_param((void*) exl3_gemv_kernel<bits, c_fp32, cb, SPLIT_K>, GP_gemm_A, 0);
        graph->record_param((void*) exl3_gemv_kernel<bits, c_fp32, cb, SPLIT_K>, GP_gemm_B_trellis, 1);
        graph->record_param((void*) exl3_gemv_kernel<bits, c_fp32, cb, SPLIT_K>, GP_gemm_C, 2);
        graph->record_param((void*) exl3_gemv_kernel<bits, c_fp32, cb, SPLIT_K>, GP_end, 0);
    }
}

template <int bits, bool c_fp32, int cb>
void dispatch_exl3_gemv_split_k
(
    int split_k,
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    int size_k,
    int size_n,
    dim3 blocks,
    dim3 threads,
    cudaStream_t stream,
    Graph* graph
)
{
    switch (split_k)
    {
        case 1:  launch_exl3_gemv_kernel<bits, c_fp32, cb, 1>(A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 2:  launch_exl3_gemv_kernel<bits, c_fp32, cb, 2>(A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 4:  launch_exl3_gemv_kernel<bits, c_fp32, cb, 4>(A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 8:  launch_exl3_gemv_kernel<bits, c_fp32, cb, 8>(A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 16: launch_exl3_gemv_kernel<bits, c_fp32, cb, 16>(A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        default: TORCH_CHECK(false, "Invalid SPLIT_K for exl3_gemv: ", split_k);
    }
}

template <int bits, bool c_fp32>
void dispatch_exl3_gemv_cb
(
    int cb,
    int split_k,
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    int size_k,
    int size_n,
    dim3 blocks,
    dim3 threads,
    cudaStream_t stream,
    Graph* graph
)
{
    switch (cb)
    {
        case 0: dispatch_exl3_gemv_split_k<bits, c_fp32, 0>(split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 1: dispatch_exl3_gemv_split_k<bits, c_fp32, 1>(split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 2: dispatch_exl3_gemv_split_k<bits, c_fp32, 2>(split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        default: TORCH_CHECK(false, "Invalid EXL3 GEMV codebook");
    }
}

template <bool c_fp32>
void dispatch_exl3_gemv_bits
(
    int bits,
    int cb,
    int split_k,
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    int size_k,
    int size_n,
    dim3 blocks,
    dim3 threads,
    cudaStream_t stream,
    Graph* graph
)
{
    switch (bits)
    {
        case 1: dispatch_exl3_gemv_cb<1, c_fp32>(cb, split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 2: dispatch_exl3_gemv_cb<2, c_fp32>(cb, split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 3: dispatch_exl3_gemv_cb<3, c_fp32>(cb, split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 4: dispatch_exl3_gemv_cb<4, c_fp32>(cb, split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 5: dispatch_exl3_gemv_cb<5, c_fp32>(cb, split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 6: dispatch_exl3_gemv_cb<6, c_fp32>(cb, split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 7: dispatch_exl3_gemv_cb<7, c_fp32>(cb, split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 8: dispatch_exl3_gemv_cb<8, c_fp32>(cb, split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        default: TORCH_CHECK(false, "No EXL3 GEMV kernel for K=", bits);
    }
}

template <bool c_fp32, int cb, int SPLIT_K>
void launch_exl3_gemv_m2_kernel
(
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    int size_k,
    int size_n,
    dim3 blocks,
    dim3 threads,
    cudaStream_t stream,
    Graph* graph
)
{
    exl3_gemv_m2_kernel<c_fp32, cb, SPLIT_K><<<blocks, threads, 0, stream>>>
    (
        A_ptr,
        B_ptr,
        C_ptr,
        size_k,
        size_n
    );
    if (graph)
    {
        graph->record_param((void*) exl3_gemv_m2_kernel<c_fp32, cb, SPLIT_K>, GP_gemm_A, 0);
        graph->record_param((void*) exl3_gemv_m2_kernel<c_fp32, cb, SPLIT_K>, GP_gemm_B_trellis, 1);
        graph->record_param((void*) exl3_gemv_m2_kernel<c_fp32, cb, SPLIT_K>, GP_gemm_C, 2);
        graph->record_param((void*) exl3_gemv_m2_kernel<c_fp32, cb, SPLIT_K>, GP_end, 0);
    }
}

template <bool c_fp32, int cb>
void dispatch_exl3_gemv_m2_split_k
(
    int split_k,
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    int size_k,
    int size_n,
    dim3 blocks,
    dim3 threads,
    cudaStream_t stream,
    Graph* graph
)
{
    switch (split_k)
    {
        case 1:  launch_exl3_gemv_m2_kernel<c_fp32, cb, 1>(A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 2:  launch_exl3_gemv_m2_kernel<c_fp32, cb, 2>(A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 4:  launch_exl3_gemv_m2_kernel<c_fp32, cb, 4>(A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 8:  launch_exl3_gemv_m2_kernel<c_fp32, cb, 8>(A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 16: launch_exl3_gemv_m2_kernel<c_fp32, cb, 16>(A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        default: TORCH_CHECK(false, "Invalid SPLIT_K for exl3_gemv M=2: ", split_k);
    }
}

template <bool c_fp32>
void dispatch_exl3_gemv_m2_cb
(
    int cb,
    int split_k,
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    int size_k,
    int size_n,
    dim3 blocks,
    dim3 threads,
    cudaStream_t stream,
    Graph* graph
)
{
    switch (cb)
    {
        case 0: dispatch_exl3_gemv_m2_split_k<c_fp32, 0>(split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 1: dispatch_exl3_gemv_m2_split_k<c_fp32, 1>(split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 2: dispatch_exl3_gemv_m2_split_k<c_fp32, 2>(split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        default: TORCH_CHECK(false, "Invalid EXL3 GEMV codebook");
    }
}

template <int bits, bool c_fp32, int cb, int SPLIT_K>
void launch_exl3_gemv_m3_kernel
(
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    int size_k,
    int size_n,
    dim3 blocks,
    dim3 threads,
    cudaStream_t stream,
    Graph* graph
)
{
    exl3_gemv_m3_kernel<bits, c_fp32, cb, SPLIT_K><<<blocks, threads, 0, stream>>>
    (
        A_ptr,
        B_ptr,
        C_ptr,
        size_k,
        size_n
    );
    if (graph)
    {
        graph->record_param((void*) exl3_gemv_m3_kernel<bits, c_fp32, cb, SPLIT_K>, GP_gemm_A, 0);
        graph->record_param((void*) exl3_gemv_m3_kernel<bits, c_fp32, cb, SPLIT_K>, GP_gemm_B_trellis, 1);
        graph->record_param((void*) exl3_gemv_m3_kernel<bits, c_fp32, cb, SPLIT_K>, GP_gemm_C, 2);
        graph->record_param((void*) exl3_gemv_m3_kernel<bits, c_fp32, cb, SPLIT_K>, GP_end, 0);
    }
}

template <int bits, bool c_fp32, int cb>
void dispatch_exl3_gemv_m3_split_k
(
    int split_k,
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    int size_k,
    int size_n,
    dim3 blocks,
    dim3 threads,
    cudaStream_t stream,
    Graph* graph
)
{
    switch (split_k)
    {
        case 1:  launch_exl3_gemv_m3_kernel<bits, c_fp32, cb, 1>(A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 2:  launch_exl3_gemv_m3_kernel<bits, c_fp32, cb, 2>(A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 4:  launch_exl3_gemv_m3_kernel<bits, c_fp32, cb, 4>(A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 8:  launch_exl3_gemv_m3_kernel<bits, c_fp32, cb, 8>(A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 16: launch_exl3_gemv_m3_kernel<bits, c_fp32, cb, 16>(A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        default: TORCH_CHECK(false, "Invalid SPLIT_K for exl3_gemv M=3: ", split_k);
    }
}

template <int bits, bool c_fp32>
void dispatch_exl3_gemv_m3_cb
(
    int cb,
    int split_k,
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    int size_k,
    int size_n,
    dim3 blocks,
    dim3 threads,
    cudaStream_t stream,
    Graph* graph
)
{
    switch (cb)
    {
        case 0: dispatch_exl3_gemv_m3_split_k<bits, c_fp32, 0>(split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 1: dispatch_exl3_gemv_m3_split_k<bits, c_fp32, 1>(split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 2: dispatch_exl3_gemv_m3_split_k<bits, c_fp32, 2>(split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        default: TORCH_CHECK(false, "Invalid EXL3 GEMV codebook");
    }
}

template <bool c_fp32>
void dispatch_exl3_gemv_m3_bits
(
    int bits,
    int cb,
    int split_k,
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    int size_k,
    int size_n,
    dim3 blocks,
    dim3 threads,
    cudaStream_t stream,
    Graph* graph
)
{
    switch (bits)
    {
        case 6: dispatch_exl3_gemv_m3_cb<6, c_fp32>(cb, split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        case 8: dispatch_exl3_gemv_m3_cb<8, c_fp32>(cb, split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph); break;
        default: TORCH_CHECK(false, "No EXL3 M=3 GEMV kernel for K=", bits);
    }
}

// Choose SPLIT_K to target enough warps/SM for DRAM latency hiding.
// Per-arch targets (measured by sweep on each GPU in the rig):
//   SM120 (Blackwell, 170-188 SMs): 16 warps/SM suffices (big L2, fast prefetch)
//   SM89/SM86 (Ada/Ampere):         SPLIT_K=8 floor — these archs need more warps
//                                   per SM to hide DRAM latency (smaller L2, less
//                                   aggressive prefetch), and the sweep showed sk≤4
//                                   loses to the cooperative GEMM on these cards.
int choose_split_k(int tiles_n, int tiles_k, int num_sms, int cc_major)
{
    if (num_sms <= 0) num_sms = 170;
    int target_warps = (cc_major >= 12) ? 16 : 24;
    // blocks_per_sm = how many N-tiles each SM processes
    int blocks_per_sm = (tiles_n + num_sms - 1) / num_sms;
    // SPLIT_K ≈ target_warps / blocks_per_sm
    int target_sk = (target_warps + blocks_per_sm - 1) / blocks_per_sm;
    // Round up to nearest power of 2 in {1,2,4,8,16}
    int sk = 1;
    for (int cand : {1, 2, 4, 8, 16})
    {
        if (cand >= target_sk) { sk = cand; break; }
        sk = cand;
    }
    // Non-Blackwell floor: sweep showed sk≤4 loses to cooperative GEMM on Ada/Ampere.
    if (cc_major < 12 && sk < 8 && tiles_k >= 8) sk = 8;
    // Cap: can't have more K-splits than K-tiles
    if (sk > tiles_k) sk = tiles_k;
    if (sk > 16) sk = 16;
    while (sk > 1 && (sk & (sk - 1)) != 0) sk >>= 1;  // ensure power of 2
    return sk;
}

}

/*
EXL3 GEMV (M=1, M=2 for K8, or M=3 for K6/K8), A @ B -> C

- A: row-major, shape (M, k), dtype float16, contiguous (after Hadamard if suh given)
- B: EXL3-quantized, shape (k//16, n//16, 16*bits), dtype uint16
- C: empty row-major, shape (M, n), dtype float16 or float32, contiguous
- suh: optional packed input scales/flips, shape (k//16), dtype float16
- A_had: required if suh given, temporary for input transform, shape/dtype as A
- svh: optional packed output scales/flips, shape (n//16), dtype float16

limitations:
- M == 1, M == 2 when bits == 8, or M == 3 when bits in {6, 8}
- k % 16 == 0
- n % 16 == 0
*/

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
)
{

    const at::cuda::OptionalCUDAGuard device_guard(A.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    // had_r_128 (called below for the input/output Hadamard transforms) reads
    // the current stream internally via getCurrentCUDAStream(). Under graph
    // capture, redirect the current stream to the capture stream so those
    // Hadamard kernels are recorded into the graph. The GEMV kernel itself is
    // launched with the explicit `stream` argument above, so this guard is
    // harmless for it.
    c10::cuda::CUDAStreamGuard stream_guard
    (
        c10::cuda::getStreamFromExternal(stream, A.device().index())
    );

    TORCH_CHECK_DIM(B, 3);
    TORCH_CHECK_SHAPES(A, -1, B, 0, 16);
    TORCH_CHECK_SHAPES(C, -1, B, 1, 16);
    TORCH_CHECK_DTYPE(A, kHalf);
    TORCH_CHECK_DTYPE(B, kShort);
    bool c_fp32 = C.dtype() == at::kFloat;
    if (!c_fp32) TORCH_CHECK_DTYPE(C, kHalf);

    // Flatten leading dims (matches exl3_gemm_gr). A may arrive as (1,K) from
    // the Python LinearEXL3.forward gate, or as (1,1,1,K) / (2,1,K) etc. from
    // the BC C++ path.
    int size_m = 1;
    int dim = A.dim();
    for (int d = 0; d < dim - 1; ++d) size_m *= A.size(d);
    int size_k = A.size(-1);
    int size_n = B.size(1) * 16;

    TORCH_CHECK(size_m >= 1 && size_m <= 3,
                "exl3_gemv requires size_m in {1, 2, 3}, got ", size_m);
    TORCH_CHECK(C.numel() == size_m * size_n,
                "exl3_gemv output shape does not match input rows");
    TORCH_CHECK(size_n % TILESIZE_N == 0, "size_n must be divisible by ", TILESIZE_N);
    TORCH_CHECK(!(mcg && mul1), "Specified both mcg and mul1");

    int cb = 0;
    if (mcg) cb = 1;
    if (mul1) cb = 2;
    int bits = B.size(2) / 16;
    TORCH_CHECK(size_m == 1 ||
                (size_m == 2 && bits == 8) ||
                (size_m == 3 && (bits == 6 || bits == 8)),
                "exl3_gemv supports M=2 for K8 and M=3 for K6/K8, got M=",
                size_m, " K=", bits);

    const half* A_ptr = (const half*) A.data_ptr();
    at::Tensor A_had_tensor;
    if (suh.has_value())
    {
        TORCH_CHECK(A_had.has_value(), "Must supply A_had with suh");
        A_had_tensor = A_had.value();
        // had_r_128 requires 2D input/output of identical shape AND dtype. A is
        // always half (checked above). A_had is expected to be half too (the
        // Python gate allocates xh as half). If a caller passed a non-half A_had,
        // require eager (allocation inside graph capture is forbidden).
        TORCH_CHECK(A_had_tensor.dtype() == at::kHalf,
                    "exl3_gemv: A_had must be half (got dtype ", A_had_tensor.dtype(), ")");
        TORCH_CHECK(A_had_tensor.numel() >= size_m * size_k,
                    "exl3_gemv: A_had too small for input rows");
        at::Tensor A_2d = A.view({size_m, size_k});
        at::Tensor A_had_2d = A_had_tensor.view({-1, size_k}).narrow(0, 0, size_m);
        had_r_128(A_2d, A_had_2d, suh, c10::nullopt, 1.0f, graph, GP_gemm_A, GP_end);
        A_ptr = (const half*) A_had_2d.data_ptr();
    }

    const uint16_t* B_ptr = (const uint16_t*) B.data_ptr();
    void* C_ptr = (void*) C.data_ptr();

    // Choose launch geometry.
    int tiles_n = size_n / 16;
    int tiles_k = size_k / 16;
    int device = A.device().index();
    int num_sms = g_get_num_sms(device);
    int cc = g_get_cc(device);
    int cc_major = (cc >= 4) ? 12 : (cc >= 3 ? 8 : 7);  // CC_BLACKWELL=4→sm12, CC_ADA=3→sm8
    int split_k = choose_split_k(tiles_n, tiles_k, num_sms, cc_major);
    // Env override for per-GPU tuning: GLM_GEMV_SPLIT_K=<1|2|4|8|16>
    // (0 = auto, the default)
    if (const char* env = std::getenv("GLM_GEMV_SPLIT_K"))
    {
        int forced = atoi(env);
        if (forced > 0) split_k = forced;
        if (split_k > tiles_k) split_k = tiles_k;
        while (split_k > 1 && (split_k & (split_k - 1)) != 0) split_k >>= 1;
    }

    dim3 blocks(tiles_n, 1, 1);
    dim3 threads(32, split_k, 1);

    if (size_m == 3)
    {
        if (!c_fp32)
            dispatch_exl3_gemv_m3_bits<false>(bits, cb, split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph);
        else
            dispatch_exl3_gemv_m3_bits<true>(bits, cb, split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph);
    }
    else if (size_m == 2)
    {
        if (!c_fp32)
            dispatch_exl3_gemv_m2_cb<false>(cb, split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph);
        else
            dispatch_exl3_gemv_m2_cb<true>(cb, split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph);
    }
    else
    {
        if (!c_fp32)
            dispatch_exl3_gemv_bits<false>(bits, cb, split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph);
        else
            dispatch_exl3_gemv_bits<true>(bits, cb, split_k, A_ptr, B_ptr, C_ptr, size_k, size_n, blocks, threads, stream, graph);
    }

    if (svh.has_value())
    {
        at::Tensor C_2d = C.view({size_m, size_n});
        had_r_128(C_2d, C_2d, c10::nullopt, svh, 1.0f, graph, GP_gemm_C, GP_gemm_C);
    }

    cuda_check(cudaPeekAtLastError());
}

// =============================================================================
// F2 Track B Phase 3: pointer-list M=1 GEMV launcher for routed MoE experts.
// =============================================================================

namespace
{

// Launch wrappers for the batched GEMV kernel (Stage 2). Records graph params
// for the GEMV math stage so A_had/C/indices can be patched at replay. Kernel
// arg offsets in exl3_gemv_mgemm_kernel: A_had=0, B_list=1, C=2, indices=...
// (see cudaLaunchKernel arg order in exl3_gemv_mgemm_gr below).
template <int bits, bool c_fp32, int cb, int SPLIT_K>
void launch_exl3_gemv_mgemm_kernel
(
    const half* A_had_ptr,
    const uintptr_t* B_list_ptr,
    void* C_ptr,
    const int64_t* indices_ptr,
    int K,
    int N,
    int num_slots,
    int min_index,
    int max_index,
    dim3 blocks,
    dim3 threads,
    cudaStream_t stream,
    Graph* graph
)
{
    exl3_gemv_mgemm_kernel<bits, c_fp32, cb, SPLIT_K><<<blocks, threads, 0, stream>>>
    (
        A_had_ptr,
        B_list_ptr,
        C_ptr,
        indices_ptr,
        K, N, num_slots, min_index, max_index
    );
    // Kernel arg offsets (from the cudaLaunchKernel arg array in exl3_gemv_mgemm_gr):
    //   0: A_had_ptr, 1: B_list_ptr, 2: C_ptr, 3: indices_ptr
    if (graph)
    {
        graph->record_param((void*) exl3_gemv_mgemm_kernel<bits, c_fp32, cb, SPLIT_K>, GP_mgemm_C, 2);
        graph->record_param((void*) exl3_gemv_mgemm_kernel<bits, c_fp32, cb, SPLIT_K>, GP_mgemm_indices, 3);
        graph->record_param((void*) exl3_gemv_mgemm_kernel<bits, c_fp32, cb, SPLIT_K>, GP_end, 0);
    }
}

template <int bits, bool c_fp32, int cb>
void dispatch_exl3_gemv_mgemm_split_k
(
    int split_k,
    const half* A_had_ptr,
    const uintptr_t* B_list_ptr,
    void* C_ptr,
    const int64_t* indices_ptr,
    int K, int N, int num_slots, int min_index, int max_index,
    dim3 blocks, dim3 threads,
    cudaStream_t stream, Graph* graph
)
{
    switch (split_k)
    {
        case 1:  launch_exl3_gemv_mgemm_kernel<bits, c_fp32, cb, 1>(A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        case 2:  launch_exl3_gemv_mgemm_kernel<bits, c_fp32, cb, 2>(A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        case 4:  launch_exl3_gemv_mgemm_kernel<bits, c_fp32, cb, 4>(A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        case 8:  launch_exl3_gemv_mgemm_kernel<bits, c_fp32, cb, 8>(A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        case 16: launch_exl3_gemv_mgemm_kernel<bits, c_fp32, cb, 16>(A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        default: TORCH_CHECK(false, "Invalid SPLIT_K for exl3_gemv_mgemm: ", split_k);
    }
}

template <int bits, bool c_fp32>
void dispatch_exl3_gemv_mgemm_cb
(
    int cb,
    int split_k,
    const half* A_had_ptr,
    const uintptr_t* B_list_ptr,
    void* C_ptr,
    const int64_t* indices_ptr,
    int K, int N, int num_slots, int min_index, int max_index,
    dim3 blocks, dim3 threads,
    cudaStream_t stream, Graph* graph
)
{
    switch (cb)
    {
        case 0: dispatch_exl3_gemv_mgemm_split_k<bits, c_fp32, 0>(split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        case 1: dispatch_exl3_gemv_mgemm_split_k<bits, c_fp32, 1>(split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        case 2: dispatch_exl3_gemv_mgemm_split_k<bits, c_fp32, 2>(split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        default: TORCH_CHECK(false, "Invalid EXL3 GEMV codebook");
    }
}

template <bool c_fp32>
void dispatch_exl3_gemv_mgemm_bits
(
    int bits, int cb, int split_k,
    const half* A_had_ptr,
    const uintptr_t* B_list_ptr,
    void* C_ptr,
    const int64_t* indices_ptr,
    int K, int N, int num_slots, int min_index, int max_index,
    dim3 blocks, dim3 threads,
    cudaStream_t stream, Graph* graph
)
{
    switch (bits)
    {
        case 1: dispatch_exl3_gemv_mgemm_cb<1, c_fp32>(cb, split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        case 2: dispatch_exl3_gemv_mgemm_cb<2, c_fp32>(cb, split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        case 3: dispatch_exl3_gemv_mgemm_cb<3, c_fp32>(cb, split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        case 4: dispatch_exl3_gemv_mgemm_cb<4, c_fp32>(cb, split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        case 5: dispatch_exl3_gemv_mgemm_cb<5, c_fp32>(cb, split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        case 6: dispatch_exl3_gemv_mgemm_cb<6, c_fp32>(cb, split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        case 7: dispatch_exl3_gemv_mgemm_cb<7, c_fp32>(cb, split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        case 8: dispatch_exl3_gemv_mgemm_cb<8, c_fp32>(cb, split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        default: TORCH_CHECK(false, "No EXL3 GEMV mgemm kernel for K=", bits);
    }
}

template <bool c_fp32, int cb, int SPLIT_K>
void launch_exl3_gemv_mgemm_m2_kernel
(
    const half* A_had_ptr,
    const uintptr_t* B_list_ptr,
    void* C_ptr,
    const int64_t* indices_ptr,
    int K, int N, int num_slots, int min_index, int max_index,
    dim3 blocks, dim3 threads,
    cudaStream_t stream, Graph* graph
)
{
    exl3_gemv_mgemm_m2_kernel<c_fp32, cb, SPLIT_K><<<blocks, threads, 0, stream>>>
    (
        A_had_ptr,
        B_list_ptr,
        C_ptr,
        indices_ptr,
        K, N, num_slots, min_index, max_index
    );
    if (graph)
    {
        graph->record_param((void*) exl3_gemv_mgemm_m2_kernel<c_fp32, cb, SPLIT_K>, GP_mgemm_C, 2);
        graph->record_param((void*) exl3_gemv_mgemm_m2_kernel<c_fp32, cb, SPLIT_K>, GP_mgemm_indices, 3);
        graph->record_param((void*) exl3_gemv_mgemm_m2_kernel<c_fp32, cb, SPLIT_K>, GP_end, 0);
    }
}

template <bool c_fp32, int cb>
void dispatch_exl3_gemv_mgemm_m2_split_k
(
    int split_k,
    const half* A_had_ptr,
    const uintptr_t* B_list_ptr,
    void* C_ptr,
    const int64_t* indices_ptr,
    int K, int N, int num_slots, int min_index, int max_index,
    dim3 blocks, dim3 threads,
    cudaStream_t stream, Graph* graph
)
{
    switch (split_k)
    {
        case 1:  launch_exl3_gemv_mgemm_m2_kernel<c_fp32, cb, 1>(A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        case 2:  launch_exl3_gemv_mgemm_m2_kernel<c_fp32, cb, 2>(A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        case 4:  launch_exl3_gemv_mgemm_m2_kernel<c_fp32, cb, 4>(A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        case 8:  launch_exl3_gemv_mgemm_m2_kernel<c_fp32, cb, 8>(A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        case 16: launch_exl3_gemv_mgemm_m2_kernel<c_fp32, cb, 16>(A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        default: TORCH_CHECK(false, "Invalid SPLIT_K for exl3_gemv_mgemm M=2: ", split_k);
    }
}

template <bool c_fp32>
void dispatch_exl3_gemv_mgemm_m2_cb
(
    int cb, int split_k,
    const half* A_had_ptr,
    const uintptr_t* B_list_ptr,
    void* C_ptr,
    const int64_t* indices_ptr,
    int K, int N, int num_slots, int min_index, int max_index,
    dim3 blocks, dim3 threads,
    cudaStream_t stream, Graph* graph
)
{
    switch (cb)
    {
        case 0: dispatch_exl3_gemv_mgemm_m2_split_k<c_fp32, 0>(split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        case 1: dispatch_exl3_gemv_mgemm_m2_split_k<c_fp32, 1>(split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        case 2: dispatch_exl3_gemv_mgemm_m2_split_k<c_fp32, 2>(split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, K, N, num_slots, min_index, max_index, blocks, threads, stream, graph); break;
        default: TORCH_CHECK(false, "Invalid EXL3 GEMV codebook");
    }
}

}  // namespace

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
)
{
    const at::cuda::OptionalCUDAGuard device_guard(A.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    // Redirect the "current" stream to the capture stream so the standalone
    // input-Hadamard and any other at::* ops launch on the right stream under
    // graph capture. (The batched kernels below use the explicit `stream` arg.)
    c10::cuda::CUDAStreamGuard stream_guard
    (
        c10::cuda::getStreamFromExternal(stream, A.device().index())
    );

    TORCH_CHECK_DTYPE(A, kHalf);
    TORCH_CHECK_DTYPE(B, kLong);
    TORCH_CHECK_DTYPE(suh, kLong);
    TORCH_CHECK_DTYPE(svh, kLong);
    TORCH_CHECK_DIM(B, 1);
    TORCH_CHECK_DIM(suh, 1);
    TORCH_CHECK_DIM(svh, 1);
    bool c_fp32 = C.dtype() == at::kFloat;
    if (!c_fp32) TORCH_CHECK_DTYPE(C, kHalf);

    // A: [bszm_in, M, K], where pointer-batched dense gate/up also supports M=2.
    TORCH_CHECK(A.dim() == 3, "exl3_gemv_mgemm_gr: A must be 3D");
    int bszm_in = A.size(0);
    int size_m = A.size(1);
    int size_k = A.size(2);
    TORCH_CHECK(size_m == 1 || size_m == 2,
                "exl3_gemv_mgemm_gr: M must be 1 or 2");

    // C: [bszm_out, M, N]
    TORCH_CHECK(C.dim() == 3, "exl3_gemv_mgemm_gr: C must be 3D");
    int bszm_out = C.size(0);
    int size_n = C.size(2);
    TORCH_CHECK(C.size(1) == size_m,
                "exl3_gemv_mgemm_gr: A and C row counts differ");

    // num_slots = max(bszm_in, bszm_out). For gate/up bszm_in=1, bszm_out=num_experts.
    // For down bszm_in=bszm_out=num_experts.
    int num_slots = MAX(bszm_in, bszm_out);
    if (indices)
    {
        TORCH_CHECK_DIM(indices.value(), 2);
        int num_indices = indices.value().size(1);
        TORCH_CHECK(num_indices <= num_slots, "mgemm: too many indices for tensor batch");
        if (bszm_in > num_indices) bszm_in = num_indices;
        if (bszm_out > num_indices) bszm_out = num_indices;
        num_slots = MAX(bszm_in, bszm_out);
    }

    TORCH_CHECK(size_n % TILESIZE_N == 0, "size_n must be divisible by ", TILESIZE_N);
    TORCH_CHECK(!(mcg && mul1), "Specified both mcg and mul1");

    int cb = 0;
    if (mcg) cb = 1;
    if (mul1) cb = 2;
    int bits = K;  // trellis last dim is 16*K; bits == K
    TORCH_CHECK(size_m == 1 || bits == 8,
                "exl3_gemv_mgemm_gr M=2 requires an 8-bit bank");
    TORCH_CHECK(size_m == 1 || !weights,
                "exl3_gemv_mgemm_gr M=2 does not support weighted reduction");
    TORCH_CHECK(A_had.numel() >= num_slots * size_m * size_k,
                "exl3_gemv_mgemm_gr: A_had is too small");

    // Raw pointers
    const half* A_ptr = (const half*) A.data_ptr();
    const uintptr_t* B_list_ptr = (const uintptr_t*) B.data_ptr();
    const uintptr_t* suh_list_ptr = (const uintptr_t*) suh.data_ptr();
    const uintptr_t* svh_list_ptr = (const uintptr_t*) svh.data_ptr();
    half* A_had_ptr = (half*) A_had.data_ptr();
    void* C_ptr = (void*) C.data_ptr();
    const int64_t* indices_ptr = indices ? (const int64_t*) indices.value().data_ptr() : nullptr;
    const half* weights_ptr = weights ? (const half*) weights.value().data_ptr() : nullptr;

    // If no min/max filter is set (-1, -1 from Python = "no split"), use a wide
    // range that includes all valid expert indices. We can't use INT_MIN/INT_MAX
    // because idx-min_index would overflow; instead use [0, num_experts_in_list).
    // The pointer list B has B.numel() entries.
    int eff_min = min_index;
    int eff_max = max_index;
    if (eff_min < 0 && eff_max < 0)
    {
        eff_min = 0;
        eff_max = B.numel();  // all experts in the pointer list are valid
    }

    // ---- Stage 1: batched input Hadamard ----
    // Grid: (1, K/128, num_slots), block: (32,)
    {
        dim3 blocks_had(1, size_k / 128, num_slots);
        dim3 threads_had(32);
        // Graph params: patch A (the dynamic layer input) and indices. A_had is
        // a persistent scratch buffer. Kernel arg offsets: A=0, A_had=1,
        // suh_list=2, indices=3. Record under the correct template instantiation.
        if (size_m == 2)
        {
            exl3_gemv_mgemm_input_had_m2_kernel<<<blocks_had, threads_had, 0, stream>>>
            (
                A_ptr, A_had_ptr, suh_list_ptr, indices_ptr,
                size_k, bszm_in, eff_min, eff_max
            );
            if (graph)
            {
                graph->record_param((void*) exl3_gemv_mgemm_input_had_m2_kernel, GP_mgemm_A, 0);
                graph->record_param((void*) exl3_gemv_mgemm_input_had_m2_kernel, GP_mgemm_indices, 3);
                graph->record_param((void*) exl3_gemv_mgemm_input_had_m2_kernel, GP_end, 0);
            }
        }
        else if (c_fp32)
        {
            exl3_gemv_mgemm_input_had_kernel<true><<<blocks_had, threads_had, 0, stream>>>
            (
                A_ptr, A_had_ptr, suh_list_ptr, indices_ptr,
                size_k, bszm_in, eff_min, eff_max
            );
            if (graph)
            {
                graph->record_param((void*) exl3_gemv_mgemm_input_had_kernel<true>, GP_mgemm_A, 0);
                graph->record_param((void*) exl3_gemv_mgemm_input_had_kernel<true>, GP_mgemm_indices, 3);
                graph->record_param((void*) exl3_gemv_mgemm_input_had_kernel<true>, GP_end, 0);
            }
        }
        else
        {
            exl3_gemv_mgemm_input_had_kernel<false><<<blocks_had, threads_had, 0, stream>>>
            (
                A_ptr, A_had_ptr, suh_list_ptr, indices_ptr,
                size_k, bszm_in, eff_min, eff_max
            );
            if (graph)
            {
                graph->record_param((void*) exl3_gemv_mgemm_input_had_kernel<false>, GP_mgemm_A, 0);
                graph->record_param((void*) exl3_gemv_mgemm_input_had_kernel<false>, GP_mgemm_indices, 3);
                graph->record_param((void*) exl3_gemv_mgemm_input_had_kernel<false>, GP_end, 0);
            }
        }
    }

    // ---- Stage 2: batched scalar GEMV ----
    int tiles_n = size_n / 16;
    int tiles_k = size_k / 16;
    int device = A.device().index();
    int num_sms = g_get_num_sms(device);
    int cc = g_get_cc(device);
    int cc_major = (cc >= 4) ? 12 : (cc >= 3 ? 8 : 7);
    int split_k = choose_split_k(tiles_n, tiles_k, num_sms, cc_major);
    if (const char* env = std::getenv("GLM_GEMV_SPLIT_K"))
    {
        int forced = atoi(env);
        if (forced > 0) split_k = forced;
        if (split_k > tiles_k) split_k = tiles_k;
        while (split_k > 1 && (split_k & (split_k - 1)) != 0) split_k >>= 1;
    }

    dim3 blocks(tiles_n, 1, num_slots);
    dim3 threads(32, split_k, 1);
    if (size_m == 2)
    {
        if (!c_fp32)
            dispatch_exl3_gemv_mgemm_m2_cb<false>(cb, split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, size_k, size_n, num_slots, eff_min, eff_max, blocks, threads, stream, graph);
        else
            dispatch_exl3_gemv_mgemm_m2_cb<true>(cb, split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, size_k, size_n, num_slots, eff_min, eff_max, blocks, threads, stream, graph);
    }
    else
    {
        if (!c_fp32)
            dispatch_exl3_gemv_mgemm_bits<false>(bits, cb, split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, size_k, size_n, num_slots, eff_min, eff_max, blocks, threads, stream, graph);
        else
            dispatch_exl3_gemv_mgemm_bits<true>(bits, cb, split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, size_k, size_n, num_slots, eff_min, eff_max, blocks, threads, stream, graph);
    }

    // ---- Stage 3: batched output Hadamard ----
    {
        dim3 blocks_ohad(1, size_n / 128, num_slots);
        dim3 threads_ohad(32);
        if (size_m == 2 && c_fp32)
        {
            exl3_gemv_mgemm_output_had_m2_kernel<true><<<blocks_ohad, threads_ohad, 0, stream>>>
            (
                C_ptr, svh_list_ptr, indices_ptr,
                size_n, eff_min, eff_max
            );
        }
        else if (size_m == 2)
        {
            exl3_gemv_mgemm_output_had_m2_kernel<false><<<blocks_ohad, threads_ohad, 0, stream>>>
            (
                C_ptr, svh_list_ptr, indices_ptr,
                size_n, eff_min, eff_max
            );
        }
        else if (c_fp32)
        {
            exl3_gemv_mgemm_output_had_kernel<true><<<blocks_ohad, threads_ohad, 0, stream>>>
            (
                C_ptr, svh_list_ptr, indices_ptr, weights_ptr,
                size_n, eff_min, eff_max
            );
            if (graph)
            {
                graph->record_param((void*) exl3_gemv_mgemm_output_had_kernel<true>, GP_mgemm_weights, 4);
                graph->record_param((void*) exl3_gemv_mgemm_output_had_kernel<true>, GP_end, 0);
            }
        }
        else
        {
            exl3_gemv_mgemm_output_had_kernel<false><<<blocks_ohad, threads_ohad, 0, stream>>>
            (
                C_ptr, svh_list_ptr, indices_ptr, weights_ptr,
                size_n, eff_min, eff_max
            );
            if (graph)
            {
                graph->record_param((void*) exl3_gemv_mgemm_output_had_kernel<false>, GP_mgemm_weights, 4);
                graph->record_param((void*) exl3_gemv_mgemm_output_had_kernel<false>, GP_end, 0);
            }
        }
    }

    // ---- Stage 4: weighted reduce (down projection only — weights provided) ----
    if (weights_ptr)
    {
        // Zero out row 0 first, then sum. Actually the GEMV already wrote each
        // slot's output Hadamard (including the weighted scale) into C[slot].
        // We need C[0] = sum over valid slots of C[slot]. But C[0] itself holds
        // slot 0's contribution, so we sum all slots (including 0) into C[0].
        // The reduce kernel handles this by accumulating into C[0].
        int reduce_blocks = (size_n + 31) / 32;
        if (c_fp32)
        {
            exl3_gemv_mgemm_reduce_kernel<true><<<reduce_blocks, 32, 0, stream>>>
            (
                C_ptr, indices_ptr, size_n, num_slots, eff_min, eff_max
            );
            if (graph)
            {
                graph->record_param((void*) exl3_gemv_mgemm_reduce_kernel<true>, GP_mgemm_indices, 1);
                graph->record_param((void*) exl3_gemv_mgemm_reduce_kernel<true>, GP_end, 0);
            }
        }
        else
        {
            exl3_gemv_mgemm_reduce_kernel<false><<<reduce_blocks, 32, 0, stream>>>
            (
                C_ptr, indices_ptr, size_n, num_slots, eff_min, eff_max
            );
            if (graph)
            {
                graph->record_param((void*) exl3_gemv_mgemm_reduce_kernel<false>, GP_mgemm_indices, 1);
                graph->record_param((void*) exl3_gemv_mgemm_reduce_kernel<false>, GP_end, 0);
            }
        }
    }

    cuda_check(cudaPeekAtLastError());
}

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
)
{
    TORCH_CHECK(graph == nullptr, "exl3_gemv_mgemm_gr_grouped does not support Graph capture yet");
    const at::cuda::OptionalCUDAGuard device_guard(A.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(A, kHalf);
    TORCH_CHECK_DTYPE(B, kLong);
    TORCH_CHECK_DTYPE(suh, kLong);
    TORCH_CHECK_DTYPE(svh, kLong);
    TORCH_CHECK_DTYPE(indices, kLong);
    TORCH_CHECK_DIM(B, 1);
    TORCH_CHECK_DIM(suh, 1);
    TORCH_CHECK_DIM(svh, 1);
    TORCH_CHECK_DIM(indices, 2);
    TORCH_CHECK(A.dim() == 3, "exl3_gemv_mgemm_gr_grouped: A must be 3D");
    TORCH_CHECK(C.dim() == 3, "exl3_gemv_mgemm_gr_grouped: C must be 3D");
    TORCH_CHECK(A.size(1) == 1, "exl3_gemv_mgemm_gr_grouped: A.size(1) must be 1");
    TORCH_CHECK(C.size(1) == 1, "exl3_gemv_mgemm_gr_grouped: C.size(1) must be 1");
    TORCH_CHECK(slots_per_token > 0, "exl3_gemv_mgemm_gr_grouped: slots_per_token must be positive");
    TORCH_CHECK(indices.size(1) == slots_per_token, "exl3_gemv_mgemm_gr_grouped: indices.size(1) != slots_per_token");

    int num_tokens = indices.size(0);
    int num_slots = num_tokens * slots_per_token;
    int size_k = A.size(2);
    int size_n = C.size(2);
    TORCH_CHECK(C.size(0) >= num_slots, "exl3_gemv_mgemm_gr_grouped: C has too few slots");
    TORCH_CHECK(A_had.dim() == 3 && A_had.size(0) >= num_slots && A_had.size(1) == 1 && A_had.size(2) == size_k,
                "exl3_gemv_mgemm_gr_grouped: bad A_had shape");
    if (input_per_token)
    {
        TORCH_CHECK(A.size(0) >= num_tokens, "exl3_gemv_mgemm_gr_grouped: A has too few token rows");
    }
    else
    {
        TORCH_CHECK(A.size(0) >= num_slots, "exl3_gemv_mgemm_gr_grouped: A has too few slot rows");
    }
    TORCH_CHECK(size_n % TILESIZE_N == 0, "size_n must be divisible by ", TILESIZE_N);
    TORCH_CHECK(!(mcg && mul1), "Specified both mcg and mul1");
    if (weights)
    {
        TORCH_CHECK_DTYPE(weights.value(), kHalf);
        TORCH_CHECK_DIM(weights.value(), 2);
        TORCH_CHECK(weights.value().size(0) == num_tokens && weights.value().size(1) == slots_per_token,
                    "exl3_gemv_mgemm_gr_grouped: bad weights shape");
    }

    int eff_min = min_index;
    int eff_max = max_index;
    if (eff_min < 0 && eff_max < 0)
    {
        eff_min = 0;
        eff_max = B.numel();
    }

    bool c_fp32 = C.dtype() == at::kFloat;
    if (!c_fp32) TORCH_CHECK_DTYPE(C, kHalf);

    int cb = 0;
    if (mcg) cb = 1;
    if (mul1) cb = 2;
    int bits = K;

    const half* A_ptr = (const half*) A.data_ptr();
    const uintptr_t* B_list_ptr = (const uintptr_t*) B.data_ptr();
    const uintptr_t* suh_list_ptr = (const uintptr_t*) suh.data_ptr();
    const uintptr_t* svh_list_ptr = (const uintptr_t*) svh.data_ptr();
    half* A_had_ptr = (half*) A_had.data_ptr();
    void* C_ptr = (void*) C.data_ptr();
    const int64_t* indices_ptr = (const int64_t*) indices.data_ptr();
    const half* weights_ptr = weights ? (const half*) weights.value().data_ptr() : nullptr;

    {
        dim3 blocks_had(1, size_k / 128, num_slots);
        dim3 threads_had(32);
        if (c_fp32)
        {
            exl3_gemv_mgemm_input_had_grouped_kernel<true><<<blocks_had, threads_had, 0, stream>>>
            (
                A_ptr, A_had_ptr, suh_list_ptr, indices_ptr,
                size_k, slots_per_token, input_per_token, eff_min, eff_max
            );
        }
        else
        {
            exl3_gemv_mgemm_input_had_grouped_kernel<false><<<blocks_had, threads_had, 0, stream>>>
            (
                A_ptr, A_had_ptr, suh_list_ptr, indices_ptr,
                size_k, slots_per_token, input_per_token, eff_min, eff_max
            );
        }
    }

    int tiles_n = size_n / 16;
    int tiles_k = size_k / 16;
    int device = A.device().index();
    int num_sms = g_get_num_sms(device);
    int cc = g_get_cc(device);
    int cc_major = (cc >= 4) ? 12 : (cc >= 3 ? 8 : 7);
    int split_k = choose_split_k(tiles_n, tiles_k, num_sms, cc_major);
    if (const char* env = std::getenv("GLM_GEMV_SPLIT_K"))
    {
        int forced = atoi(env);
        if (forced > 0) split_k = forced;
        if (split_k > tiles_k) split_k = tiles_k;
        while (split_k > 1 && (split_k & (split_k - 1)) != 0) split_k >>= 1;
    }

    dim3 blocks(tiles_n, 1, num_slots);
    dim3 threads(32, split_k, 1);
    if (!c_fp32)
        dispatch_exl3_gemv_mgemm_bits<false>(bits, cb, split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, size_k, size_n, num_slots, eff_min, eff_max, blocks, threads, stream, nullptr);
    else
        dispatch_exl3_gemv_mgemm_bits<true>(bits, cb, split_k, A_had_ptr, B_list_ptr, C_ptr, indices_ptr, size_k, size_n, num_slots, eff_min, eff_max, blocks, threads, stream, nullptr);

    {
        dim3 blocks_ohad(1, size_n / 128, num_slots);
        dim3 threads_ohad(32);
        if (c_fp32)
        {
            exl3_gemv_mgemm_output_had_kernel<true><<<blocks_ohad, threads_ohad, 0, stream>>>
            (
                C_ptr, svh_list_ptr, indices_ptr, weights_ptr,
                size_n, eff_min, eff_max
            );
        }
        else
        {
            exl3_gemv_mgemm_output_had_kernel<false><<<blocks_ohad, threads_ohad, 0, stream>>>
            (
                C_ptr, svh_list_ptr, indices_ptr, weights_ptr,
                size_n, eff_min, eff_max
            );
        }
    }

    if (weights_ptr)
    {
        dim3 reduce_blocks((size_n + 31) / 32, num_tokens);
        if (c_fp32)
        {
            exl3_gemv_mgemm_grouped_reduce_kernel<true><<<reduce_blocks, 32, 0, stream>>>
            (
                C_ptr, indices_ptr, size_n, slots_per_token, eff_min, eff_max
            );
        }
        else
        {
            exl3_gemv_mgemm_grouped_reduce_kernel<false><<<reduce_blocks, 32, 0, stream>>>
            (
                C_ptr, indices_ptr, size_n, slots_per_token, eff_min, eff_max
            );
        }
    }

    cuda_check(cudaPeekAtLastError());
}
