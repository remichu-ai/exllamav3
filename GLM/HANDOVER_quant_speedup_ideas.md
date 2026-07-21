# HANDOVER: EXL3 Quant Speedup Ideas (Decode → Prefill)

**Date:** 2026-07-03
**Branch:** `glm5.2-phase1`
**Origin session:** EXL3 quantization analysis + decode profiling on GLM-5.2 mini model.

This doc is the continuation point for a **new session**. It captures the
verified facts from the analysis/profiling, then lists concrete speedup ideas
**ranked for experimentation, decode first, then prefill**. Each idea states
what is *measured* vs *hypothesis* so the next session does not re-derive what
is already known.

**Companion profiling scripts** (already written, commit them):
- `GLM/profile_quant_dequant.py` — torch profiler decode harness (mini model, single GPU)
- `GLM/ncu_target_decode.py` — minimal decode loop for `ncu` to attach to
- Raw ncu CSVs: `GLM/logs/ncu_quant_metrics.csv`, `GLM/logs/ncu_quant_metrics_v2.csv`,
  `GLM/logs/ncu_attn_metrics.csv`
- Logged results: `GLM/experiment_result.md` (2026-07-03 entry)

---

## 0. Hardware facts — READ FIRST (these correct earlier assumptions)

This rig's primary GPUs are **RTX PRO 6000 Blackwell, compute capability 12.0
(SM120)** — confirmed via `nvidia-smi --query-gpu=name,compute_cap`.

**What SM120 does NOT have:**
- ❌ **`tcgen05`** — SM100/B200 (datacenter) only. Do NOT propose `tcgen05` kernels.
- ❌ **`wgmma`** — Hopper (SM90) only. SM120 uses the Ampere-era warp-level
  `mma.sync.aligned.m16n8k16` (this is what every EXL3 kernel currently emits).

**What SM120 DOES have (verified via `ncu --query-metrics` on this hardware):**
- ✅ **FP8 tensor path** (`sm__ops_path_tensor_src_fp8`, 60 FP8-related metrics present)
- ✅ **FP4 tensor path** (`sm__ops_path_tensor_src_fp4_dst_fp32`,
  `sm__ops_path_tensor_src_fp4_fp6_dst_fp16`)
- ✅ **FP6 tensor path** (`sm__ops_path_tensor_src_fp4_fp6_dst_fp16`)
- These are exposed via the standard `mma.sync` (HMMA/QMMA) instructions, not `tcgen05`.

**Inference:** FP8/FP4/FP6 *tensor cores exist on SM120* and can be targeted with
new kernels. The current EXL3 kernels use none of them — everything decodes to
FP16 and runs `mma.m16n8k16.f32.f16.f16.f32`. Whether low-precision tensor cores
actually help depends on the regime (see decode vs prefill sections below).

Full GPU list: cuda:0/5 = RTX PRO 6000 Blackwell (SM120), cuda:6 = RTX 5090
(SM120), cuda:2 = RTX 4090 (SM89), cuda:1/3/4 = RTX 3090 (SM86).

---

## 1. How EXL3 inference works today (verified from source + profiling)

**Storage:** weights are packed integer trellis codes, K bits per weight
(K=2 or 3 for the bulk of GLM-5.2; K=4 for attention projections; K=8 for lm_head).
Fractional model bpw (2.25/3.0) = *average across layers* with different integer K.

**Dequant target during inference: FP16, always.** There is no codebook table
and no separate dequant pass. Inside the GEMM kernel, each 16-bit packed word is
decoded by ~3 integer instructions (`codebook.cuh:26-55`, three variants: 3inst /
mcg / mul1) directly into a tensor-core register. The math runs:
`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (FP16 in, FP32 accumulate).

**Two completely different dispatch paths (this matters a lot):**
- **Decode (rows ≤ 144):** `exl3.py:119` → fused `exl3_gemm` cooperative kernel.
  Inline dequant + FP16 matmul fused. No weight materialization.
  Source: `exllamav3/exllamav3_ext/quant/exl3_gemm.cu`, kernel
  `exl3_gemm_kernel` in `exl3_gemm_kernel.cuh:8`.
- **Prefill (rows > 144):** `exl3.py:123` → `reconstruct_hgemm`. This
  **materializes the entire weight matrix to FP16 in VRAM** (`ext.reconstruct`),
  then calls cuBLAS FP16 matmul (`ext.hgemm`). The packed trellis is loaded,
  expanded to a full FP16 copy, written, then re-read by cuBLAS.

**There is also `exl3_gemv`** (`exl3_gemv.cu`) — a true single-batch GEMV
kernel. It is **dead code**: bound in `bindings.cpp:103` but NOT called from
dispatch, and hardcoded to K=4/cb=0 (`exl3_gemv.cu:90`). This is idea D1 below.

---

## 2. Decode profile — MEASURED (single Blackwell, mini model)

Model: `GLM-5.2-exl3-mini-4layer-idx6` (4 layers, 3.0bpw, mcg). Single GPU to
isolate the dequant/GEMM path with no TP/NCCL noise. 4096 ctx, 4 warmup, 31
profiled decode tokens.

**Decode is latency/occupancy-bound, NOT compute-bound and NOT bandwidth-bound**
for the K=2/K=3 GEMMs that dominate the model. The tensor cores sit idle 86-93%
of the time. This is the single most important finding.

### 2a. torch profiler — where decode time goes (per family, 31 tokens)

| family | us total | us/tok | share |
|---|---|---|---|
| exl3_gemm (decode fused dequant+GEMM) | 31018 | 1000.6 | 38.3% |
| attention / flash split-KV | 22596 | 728.9 | 27.9% |
| other (cat/norm/copy/rope/argmax) | 17747 | 572.5 | 21.9% |
| exl3_mgemm (MoE batched expert GEMM) | 9025 | 291.1 | 11.1% |
| elementwise/act/norm | 658 | 21.2 | 0.8% |

### 2b. ncu — how hard each kernel is actually working

| exl3_gemm kernel | DRAM BW %peak | tensor %peak | warps active %peak | waves/SM | SM cycles active %peak |
|---|---|---|---|---|---|
| K=3, Ktile32, Ntile128 (q_a/kv_a) | 14.4% | 6.8% | 33.2% | 0.77 | 71.2% |
| K=3, Ktile32, Ntile256 (o_proj/q_b) | 37.7% | 12.4% | 33.2% | 1.00 | 92.8% |
| K=6, Ktile32, Ntile256 (lm_head 8bpw) | **87.3%** | 13.5% | 33.3% | 1.00 | 99.6% |

flash_attn (split KV): DRAM 24.0%, tensor 41.7%, warps active **8.3%**, waves/SM 2.72.

Stall reasons (K=3 GEMMs): long_scoreboard 3-5%, MIO_throttle 0.1-0.2% (both low).

### 2c. What this rules OUT for decode (measured, do not re-attempt)

- ❌ **Different codebook** (mcg/mul1/3inst) — all decode in ~3 instructions; ncu
  counted 12 int-MULs/thread; tensor cores are idle anyway. Rounding-error change.
- ❌ **FP4/FP8 native tensor cores for the K=3 GEMMs** — tensor utilization is
  6-12%; 2-4× FLOPS on idle hardware buys little. (FP4 WOULD help the lm_head at
  87% BW, but that's one matrix per token.)
- ❌ **Requant to lower bpw for the K=3 layers** — they aren't bandwidth-bound
  (14-38%), so fewer bits doesn't speed them.

---

## 3. DECODE IDEAS — ranked for experimentation (try these FIRST)

Baseline to beat (full model, current hardware, 8192 ctx, dense BF16 decode):
**25.28 tok/s** contig ON + `GLM_MLA_DECODE_EINSUM_FP16=1`. See `AGENTS.md`
fast-iterate section for the exact command. Mini-model profile numbers above are
diagnostic only; speed gains must be validated on the full model.

### D1. Wire up + tune a bsz=1 GEMV kernel for K=2/K=3 (HIGHEST PRIORITY)

**Why:** The fused cooperative `exl3_gemm` runs at waves/SM < 1 for M=1 (decode).
A true GEMV (one output row) maps work across SMs far more efficiently. There is
already a dormant `exl3_gemv` kernel that is NOT in the dispatch path.

**Status of existing code:**
- `exllamav3/exllamav3_ext/quant/exl3_gemv.cu:37` — kernel exists
- `exllamav3/exllamav3_ext/quant/exl3_gemv_kernel.cuh:26` — uses the same
  `mma.m16n8k16.f16` instruction
- `bindings.cpp:103` — bound as `exl3_gemv`
- **NOT called** from `exl3.py` forward path; hardcoded to `bits=4, cb=0`
- Needs: instantiation for K∈{2,3}, cb=1 (mcg), dispatch wiring, autotuning

**Effort:** Medium (CUDA template instantiation + dispatch glue + benchmarking).
**Expected payoff:** High — directly targets the 38% that is occupancy-starved.
**Validation:** A/B vs current `exl3_gemm` at M=1 on full model decode tok/s.
Must beat 25.28 tok/s to be worth keeping.

**Risk:** GEMV may already be obsolete/unmaintained (it's dead code). If it can't
be revived, write a new M=1-specialized cooperative kernel with better grid
mapping than the current general-purpose one.

### D2. Cut the 21.9% "other" overhead (CHEAPEST TO INVESTIGATE)

**Why:** 22% of decode sits in `cat`/`copy`/`norm`/`rope`/`argmax` glue between
matmuls. That is surprisingly large and some of it is likely removable/fusable.

**Investigation steps (cheap, do first):**
1. Re-run `GLM/profile_quant_dequant.py` with `--torch_profiler` and look at the
   top CUDA ops in the "other" bucket — identify the specific `cat`/`copy` calls.
2. Check `exl3.py reconstruct_hgemm` and the MLA forward path (`mla.py`) for
   redundant copies (e.g. contiguous() calls, dtype casts, reshapes that copy).
3. The `had_r_128` input Hadamard rotation runs as a separate kernel before each
   GEMM — confirm whether it's already fused or a standalone pass.

**Likely fusable targets (hypothesis, verify):**
- RMSNorm → could fold into GEMM epilogue
- RoPE → could fold into kv_a output
- The `aten::copy_` (491 calls, 25.9ms CPU total) — may be cache/scale copies

**Effort:** Low to investigate, medium to fuse.
**Expected payoff:** High — "free" time in glue.
**Validation:** Per-region ms/tok before/after via the region profiler.

### D3. Decode-specialized MLA attention kernel

**Why:** flash-attn split-KV runs at **8.3% warps active** — even more
under-occupied than the GEMMs. It's 28% of decode time. MLA's latent attention
(head_dim 512, low-rank) does not match flash-attn's tuned sweet spot.

**Effort:** High (custom attention kernel).
**Expected payoff:** High (28% of decode).
**Note:** There is substantial prior attention-kernel work in this repo already
(see `GLM/HANDOVER_fused_mla_attention_kernel.md`, `GLM/bench_b12x_decode.py`,
the b12x SM120 FP8 path). Check what exists before starting new kernel work —
the b12x latent path may already address part of this. The dense-BF16 decode
attention is the specific gap.

### D4. Raise fused-GEMM tile occupancy for K=2/K=3

**Why:** The autotuner (`exl3_gemm.cu:210-249`) selects tile shapes per
(size_m, size_k, K, cb). At M=1 it may lack good high-occupancy candidates.

**Effort:** Medium (add tile candidates + autotune at M=1).
**Expected payoff:** Medium.
**Lower priority than D1** (D1 is a more direct fix for the same occupancy problem).

---

## 4. PREFILL IDEAS — ranked for experimentation (try AFTER decode)

**HONEST CAVEAT: prefill has NOT been profiled yet.** The ideas below are
well-reasoned hypotheses from source reading, but the decode profile already
proved hypotheses can be wrong (FP4 was expected to win decode; data killed it).
**Profile prefill before committing to any prefill kernel work.** See step 0 below.

Baseline to beat (full model, 8192 ctx, b12x extend prefill):
**11.86s TTFT / 691 tok/s**. 32k target: historical **130.5s TTFT** is the
usability blocker. See `AGENTS.md`.

### 0. PROFILE PREFILL FIRST (mandatory before P1/P2/P3)

Run ncu on the prefill path to determine whether prefill is:
- **Compute-bound** (high tensor utilization, high arithmetic intensity) → P2 (FP8) wins
- **Bandwidth/materialization-bound** (reconstruct round-trip dominates) → P1 (fused kernel) wins
- **Latency/occupancy-bound** (like decode) → neither P1 nor P2 helps much

Use `GLM/profile_prefill.py` (already exists) under ncu, targeting both
`exl3_gemm` (if the fused path is hit) and `reconstruct` + `hgemm` (the materialization
path that fires at rows > 144). Measure DRAM BW %peak and tensor %peak for the
prefill kernels specifically. **Do not assume prefill is compute-bound — measure it.**

### P1. Fused large-M dequant-GEMM kernel (eliminate weight materialization)

**Why (inferred from source):** At rows > 144, prefill switches to
`reconstruct_hgemm` (`exl3.py:141`), which materializes the FULL weight to FP16
in VRAM, then calls cuBLAS. That is: load trellis → write FP16 weight → re-read
FP16 weight → matmul. The write + re-read of a weight-sized FP16 tensor per layer
per chunk is pure overhead that a fused inline-dequant GEMM would eliminate.

**The current fused `exl3_gemm` caps at M=144** (`AUTO_RECONSTRUCT_THRESHOLD`).
A fused large-M variant (or raising the threshold with a better large-M fused
kernel) removes the round-trip.

**Effort:** High (new large-M fused kernel or extend `exl3_gemm` tile shapes for
large M, plus the inline dequant at high arithmetic intensity).
**Expected payoff:** High IF prefill is bandwidth/materialization-bound (likely).
**Validation:** A/B TTFT at 8192 and 32768. Must beat 11.86s/130.5s.

### P2. Native FP8 tensor cores for prefill (if profile shows compute-bound)

**Why:** Prefill processes whole chunks (up to 512 tokens) → large M → high
arithmetic intensity → compute-bound (unlike decode). SM120 HAS FP8 tensor cores
(`sm__ops_path_tensor_src_fp8` verified). FP8 = 2× FP16 FLOPS.

**BUT:** To use FP8 tensor cores, weights must be STORED as FP8 (8 bits), not as
EXL3's 2-3 bit trellis. You cannot feed a 2-bit trellis code to an FP8 tensor
core. So P2 requires a **different quantization** (FP8 weights), not a tweak to
EXL3. This is a large undertaking:
- Need an FP8 quantization path (per-tensor or per-channel FP8 weights)
- Need FP8 dequant/matmul kernels (standard `mma.sync` FP8 on SM120, NOT `tcgen05`)
- 8-bit weights are 3-4× larger than EXL3's 2.25bpw → may not fit in VRAM, raises footprint

**Effort:** Very high (new quant format + kernels + validation).
**Expected payoff:** Potentially large for 32k prefill — but ONLY if prefill is
confirmed compute-bound by the step-0 profile. If prefill is
materialization-bound, P1 is strictly better.
**Hardware note:** Doable on SM120 via `mma.sync` FP8. NOT `tcgen05`/`wgmma`.

### P3. (DEPRIORITORIZED — was based on tcgen05/wgmma which SM120 lacks)

Earlier idea to use Hopper `wgmma` / Blackwell `tcgen05` for higher-throughput
FP16 matmul. **Not available on SM120.** Skip this. The FP16 path is already
`mma.sync.m16n8k16`; the lever on SM120 is FP8/FP4 tensor cores (P2), not new
MMA instructions.

---

## 5. Quantization-format philosophy (background, not an action item)

For context when evaluating P2 vs EXL3: there are two competing weight-quant
strategies, optimized for opposite bottlenecks.

| | EXL3 (today) | Native FP8/FP4 (P2) |
|---|---|---|
| weight storage | 2-3 bit integer trellis | 8-bit FP8 (or 4-bit FP4) |
| dequant during compute | reconstruct to FP16 | none — compute in FP8/FP4 natively |
| tensor-core math | FP16 (`mma.m16n8k16.f16`) | FP8/FP4 (`mma` FP8 path, 2-4× FLOPS) |
| bandwidth to load weights | very low (2-3 bits) | higher (8 bits) |
| wins when | bandwidth/size is the bottleneck (decode) | compute is the bottleneck (prefill, large batch) |
| per-bit quality | excellent (GPTQ-style `ldlq` solver) | lower (esp. FP4) unless carefully calibrated |

EXL3's `ldlq` solver (`quantize.py:365-481`) is conversion-time only — it
captures the activation Hessian, Cholesky-factorizes it, and solves for the best
quantized weight column-block by column-block with lazy-batched error
compensation. It produces excellent 2-3 bit quality. It has NO inference cost.
Improving it buys quality headroom (which could be spent on lower bpw → faster),
not direct speed.

---

## 6. Recommended experiment order for the new session

1. **Commit the profiling scripts** (`GLM/profile_quant_dequant.py`,
   `GLM/ncu_target_decode.py`) and this doc first.
2. **Decode D2 investigation** (cheap): re-run profiler with `--torch_profiler`,
   identify the specific ops in the 22% "other" bucket. Find low-hanging
   removable copies/fusions.
3. **Decode D1** (highest payoff): investigate reviving/wiring `exl3_gemv` for
   K=2/K=3, cb=1, into the M=1 dispatch path. A/B against current `exl3_gemm`.
4. **Decode D3** (high payoff, high effort): check existing b12x/attention kernel
   work before starting; the dense-BF16 decode attention at 8% occupancy is the gap.
5. **Only then — prefill step 0**: profile prefill with ncu to settle
   compute-bound vs materialization-bound.
6. **Prefill P1 or P2** depending on the step-0 profile result.

**Fast-iterate rule (from AGENTS.md):** one benchmark per change, at the 8192
fast-iterate setting, compared against the previous best (25.28 decode / 11.86s
prefill). Do not run full sweeps during iteration.

---

## 7. Key file references

EXL3 kernels: `exllamav3/exllamav3_ext/quant/`
- `codebook.cuh:26-55` — the three codebook decode variants (3inst/mcg/mul1)
- `exl3_gemm.cu:282` — decode matmul entry; `:109` autotuner dispatch
- `exl3_gemm_kernel.cuh:8` — the fused cooperative kernel (uses `mma.m16n8k16.f16`)
- `exl3_gemv.cu:37` — dormant GEMV (dead code, idea D1 target)
- `exl3_dq.cuh:255` — bit-unpacking + decode dispatch per K
- `exl3_kernel_map.cu:23` — tile-shape selection by compute capability
- `exl3_devctx.cu:39` — CC detection (`prop.major >= 10` → CC_BLACKWELL)

Python dispatch: `exllamav3/modules/quant/exl3.py`
- `:9` `AUTO_RECONSTRUCT_THRESHOLD = 144` — decode/prefill dispatch boundary
- `:104` `forward` — the dispatch
- `:141` `reconstruct_hgemm` — the prefill materialization path

Quantization solver (conversion-time only): `exllamav3/modules/quant/exl3_lib/quantize.py`
- `:365` `ldlq` — the GPTQ-equivalent adaptive solve
- `:835` `regularize` — Hadamard + scale preprocessing

Profiling (this session): `GLM/profile_quant_dequant.py`, `GLM/ncu_target_decode.py`
