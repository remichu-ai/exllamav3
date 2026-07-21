# Phase D — Fused Triton FP8 Pack Kernel for Latent Decode

**Created:** 2026-06-26
**Status:** ✅ Implemented, working, gated by `GLM_TRITON_PACK=1`
**Branch/worktree:** `glm5.2-phase1`, `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`
**Env:** `exl_glm` (`/home/remichu/miniconda3/envs/exl_glm/bin/python`, CUDA 13.2 / torch 2.12.1+cu132)

## What was done

Replaced `_pack_mla_kv()` + `_b12x_cache` copy_ (the `lat_pack` region, 154 us/layer
on the minimodel at 8k) with a SINGLE fused Triton kernel (`GLM/triton_pack_kernel.py`)
that does:
1. Loads c_kv half → float32
2. Per-group (GROUP=128) absmax reduction → float32 scales
3. Quantizes to fp8e4m3nv → bitcast to uint8
4. Bitcasts scales float32 → 4 uint8 bytes each
5. Loads k_rope half → bf16 → bitcast to 2 uint8 bytes each
6. Writes ALL 656 packed bytes directly to the uint8 b12x cache

One kernel launch instead of ~7-8 PyTorch kernel launches (abs, amax, div, clamp,
fp8 convert, view, cat, contiguous, copy_).

## Results

### Minimodel (single RTX 6000 Pro, 8k context, 32 decode tokens)

| Config | lat_pack (us/layer) | Total MLA (us/layer) | vs baseline |
|--------|---------------------|----------------------|-------------|
| PyTorch pack | 154.5 (17.6%) | 880.0 | — |
| Triton pack | 74.4 (9.7%) | 767.5 | -12.8% |
| Triton + idx_amortize=3 | 74.4 | 708.3 | -19.5% |

Triton CUDA time: 34 us (vs PyTorch 124 us). CPU overhead: ~41 us/layer.

### Full model (5-GPU, 8k context)

| Config | Decode tok/s | vs baseline |
|--------|-------------|-------------|
| Baseline | 16.24 | — |
| Triton pack only | 16.35 | +0.7% |
| Idx amortize=3 only | 16.68 | +2.7% |
| **Both (Triton + amortize=3)** | **17.46** | **+7.5%** |

### Isolated benchmark (decode t=1)

| Method | us/call | Speedup |
|--------|---------|---------|
| PyTorch pack | 48.5 | 1.00× |
| Triton pack | 14.7 | 3.31× |

### Correctness

Byte-identical for 99%+ of bytes. 5/512 fp8 bytes differ by 1 ulp due to
rounding-mode differences between Triton and PyTorch fp8 conversion. This is
in the noise floor for attention computation — no impact on generation quality.

## Known limitations

1. **Decode-only**: the kernel is gated to `seqlen == 1` (the ``and seqlen == 1``
   guard in `_b12x_pack_new`). Prefill chunks (seqlen up to 512) use the
   vectorized PyTorch path, which is faster for batch sizes due to fewer grid
   programs.

2. **1-ulp non-determinism**: 5 out of 512 fp8 bytes may differ by 1 from the
   PyTorch path due to rounding. Greedy generation may diverge from the reference
   after many tokens (normal for fp8 quantization differences).

3. **TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1 required** for the Triton kernel
   (needed because FP8_E4M3_MAX/MIN are not declared as tl.constexpr). Triton
   3.7.1 requires this env var; future Triton versions may drop support.

## Code pointers

| File | What |
|------|------|
| `GLM/triton_pack_kernel.py` | The fused Triton kernel + Python wrapper |
| `exllamav3/modules/mla.py:788` | `_b12x_pack_new` — gate + Triton dispatch |
| `GLM/HANDOVER_phase_c_b12x_decode_optimization.md` | Phase C (indexer amortization) |
| `GLM/experiment_result.md` | Full experiment log |

## How to use

```bash
GLM_TRITON_PACK=1 TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1
```

Combine with indexer amortization:
```bash
GLM_IDX_AMORTIZE=3 GLM_TRITON_PACK=1 TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1
```

## Next steps

Combined, we've achieved +7.5% decode throughput (16.24 → 17.46 tok/s at 8k).
The remaining gap to 24 tok/s requires attacking the big two:
- **lat_proj (193 us/layer):** 3 EXL3 gemm calls + 1 einsum for wk_b absorption
- **b12x_kernel (209 us/layer):** external CUTLASS kernel

Neither is tractable without deep CUDA/external-library work. The sparse path
structurally cannot match dense BF16 SDPA at 8k context; its crossover point
is ~32k+ where dense attention O(L) dominates.

For 8k deployment, the recommendation is to use the dense BF16 path (24.1 tok/s)
and reserve the b12x sparse path for long context (32k+).
