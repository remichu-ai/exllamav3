# Fable_handover — GLM-5.2 Speed Roadmap (close the llama.cpp gap, then pass it)

**Date:** 2026-07-03
**Branch:** `glm5.2-phase1`
**Author session:** Fable — experiment-log synthesis + llama.cpp source analysis.
**How to use this doc:** each numbered work item (F1–F8) is self-contained and
meant to be handed to one agent session. Do them in order unless noted. Every
item lists: the measured evidence (why we believe it), a high-level
implementation idea, expected gain, and the validation gate.

**Freshness update:** 2026-07-10 — F4 and every recipe below containing
`GLM_IDX_AMORTIZE` are superseded. SGLang/vLLM use `index_topk_freq=4` as a
full/shared *layer* schedule, not a four-token target-decode cadence. ExLlama's
cross-token shortcut was removed; target decode now computes fresh top-k at each
full-indexer layer per token and shares it only with following shared layers in
the same forward. The faithful 32k eager gate measured 1526.1 prefill / 20.57
decode tok/s with coherent `unique=40 max_run=1`. Treat the old 25.49 @32k and
18.92 @64k AM2 rows as historical speed-only data, not production references.

---

## 0. State of the world (read before starting any item)

### Current native references (updated 2026-07-10)

| metric | 8k | 16k | 32k | 64k | 128k |
|---|---|---|---|---|---|
| prefill tok/s (full sparse stack) | ~691* | **1408** | **1526.1** | **475** historical | 363 |
| decode tok/s | — | **27.41** | **20.57** native eager | native rerun pending | 13.29 |
| decode tok/s (dense-only isolation, contig cache) | **29.74** | 27.37 | 21.58 | n/a | n/a |

*8k prefill is a historical pre-fix number; not re-validated. 128k is still a 2026-07-03 pre-F7-pipeline reference and should be re-tested before using it as a current long-context baseline. The 64k prefill result remains informative, but its paired decode used removed AM2 and must be rerun with native per-token selection.

Fast-iterate rule (AGENTS.md): **one benchmark per change**, currently usually the 16k setting (8k for smoke; 32k/64k only when explicitly working placement/long context), compare against previous best, always check the `gen:` line for coherence. Model: `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`, `CUDA_VISIBLE_DEVICES=0,3,4,1,2`. Current F7 tensor_p placement: `GLM/glm5_2_placement_5gpu_f7_tensorp.yaml`. Use reserve `16,16,5,2,2` + `GLM_PREFILL_PIPELINE_GRAPH=1` for the promoted 16k row; use reserve `8,8,4,1.5,2` + `GLM_PREFILL_PIPELINE_GRAPH=0` for the promoted 32k row. Exact commands live in AGENTS.md.

### The llama.cpp reference point (why this roadmap exists)

llama.cpp with GGUF UD-IQ2_M (223 GiB, **2.7 bpw — a BIGGER model than our
2.27 bpw**) measured on the same rig class:

```
pp8192: 1157.9 tok/s     tg128: 47.4 tok/s
```

vs our current best 16k prefill **1408 tok/s** and dense-isolation decode **27.37 tok/s** / hybrid decode **27.41 tok/s**. Prefill has now passed the old llama.cpp pp8192 reference at 16k, but raw decode is still far behind llama.cpp's 47.4 tok/s. Since their model reads MORE bytes per token and is still faster at decode, the remaining decode gap is **execution model/kernel path**, not quant format.

### Where llama.cpp gets its speed (verified in `/home/remichu/Downloads/llama.cpp`)

| # | mechanism | source location | our equivalent item |
|---|---|---|---|
| 1 | whole-graph CUDA graph, ONE `cudaGraphLaunch`/token/GPU | `ggml/src/ggml-cuda/ggml-cuda.cu:3298,:4484` | **F1** |
| 2 | int8-dot GEMV (`mmvq`): activations→Q8_1, weights stay quantized, `dp4a` dot | `mmvq.cu`, `quantize.cu`, `vecdotq.cuh` | **F2** |
| 3 | MLA-shape flash attention `flash_attn_ext_mma_f16<576,512>` | `fattn.cu:183` | **F3** |
| 4 | fused top-k MoE routing + `mul_mat_id` batched expert matvec | `topk-moe.cu`, `ggml-cuda.cu:3447,:2433` | F1/F2 absorb most of this |
| 5 | in-tile dequant prefill GEMM (`mmq`) — never materializes FP16 weights | `mmq.cu` | **F6** |
| 6 | zero Python, zero allocator churn at decode | fixed ggml C++ graph | F1 |

### Theoretical ceilings (so nobody over-promises)

- Active weights/token ≈ 41B params (8+1 experts × 75 MoE layers + MLA + head)
  at 2.27 bpw ≈ **12.6 GB reads/token** → pipeline bandwidth floor ≈ 7.7 ms/tok
  ≈ **~130 tok/s decode hardware roofline**. We are at ~23% of it.
- Raw non-speculative decode realistic ceiling is now lower than the original Fable estimate: **~34–36 tok/s @16k** after F2b/F4/F8-style cleanup unless a new attention/V-decompress kernel wins. With F5 (MTP speculation) on top: **~50–65 effective tok/s** is the current evidence-based target.
- Prefill F7+F9 already reached the earlier realistic target at 16k/32k/64k (**1408/1424/475 tok/s**). Remaining prefill work is now 128k validation, fixing/understanding the 64k segmented-pipeline segfault, and F6 MoE prefill-kernel work. F9 BF16 remains unpromoted until full-model quality-benchmarked.

### Measured facts that constrain design (do NOT re-litigate these)

- Dense decode was initially believed launch-overhead-bound, but the 2026-07-04 F1 audit showed the measured dispatch-air estimate was inflated; current decode is mostly GPU-kernel-bound. F1 graph code is useful infrastructure but no longer a primary speed lever.
- Sparse gather decode is **GPU-compute-bound**, not dispatch-bound. Graphs help it less. (2026-07-03 sparse dispatch entry)
- Codebook changes, FP4/FP8 tensor cores for decode, and requant-to-lower-bpw are all **ruled out by measurement** for decode (ncu 2026-07-03). Full requant to native FP8/FP4 storage is ruled out by VRAM (744 GB / 372 GB vs ~272 GB rig).
- Placement work is no longer globally paused: user explicitly unpaused enough 2.25bpw placement work to fix 32k. Result: same F7 tensor_p `27/32/9/8/2` YAML works if reserve is lowered to `8,8,4,1.5,2`. Deeper 3.0bpw/final-8-GPU placement and EP remain deferred until the last 3090 lands.
- The indexer scalar-positions bug class is fixed (9068239) — but ANY new
  prefill path must re-verify chunk-invariance (`test_b12x_extend_correctness.py
  --max_chunk 1024`).

---

## 0b. Nsight Systems addendum (2026-07-04) — read this; it re-ranks the items

Full-model nsys timeline of the production hybrid config @16k (chunk 2048),
NVTX-split into prefill/decode. Traces: `GLM/logs/nsys_hybrid_16k.nsys-rep`
(+`.sqlite`), harness `GLM/probe_nsys_profile.py`, analyzer
`GLM/analyze_nsys_sqlite.py`. Full numbers: experiment_result.md entry
"2026-07-04 01:45 nsys". Sanity: profiled run hit 615 tok/s prefill, coherent.

**Prefill @16k (TTFT 26.7s):**

| fact | number | implication |
|---|---|---|
| devices concurrently busy | 0 busy 3.4% / **1 busy 94.3%** / 2+ ~2% | pipeline chunk overlap (F7) ceiling **~3.4×** (busiest dev 7.8s vs 26.7s wall) |
| per-device busy | cuda:0 6.5s / cuda:1 7.8s / cuda:2 2.6s / **cuda:3 6.4s / cuda:4 3.4s** | 4090 with 8 layers costs as much as a Pro with 27; 3090 w/ 2 layers+head = half of 32 |
| FP32 SIMT GEMMs on 4090/3090 (`ampere_sgemm`, `cutlass_80_simt align1`) | **~4.3s of 26.6s GPU total** | non-SM120 fallback runs FP32 SIMT; BF16 tensorop is ~10× — new item **F9** |
| `exl3_moe_kernel` | **6.0s (23%)**, 9.1ms/call Pro, 14.3ms 4090, **44.9ms 3090** | MoE prefill kernel is the top compute bucket (F6's MoE half) |
| b12x prefill kernel | 2.9s (11%) | F7 kernel tuning secondary |
| `reconstruct_kernel`+`nvjet` hgemm | 0.61s + 0.79s = **~5%** | F6a reconstruct-materialization is a MUCH smaller lever than assumed at chunk 2048 |
| CPU: `cudaStreamSynchronize` 10.7s, `cudaMemcpyAsync` 9.3s CPU (26k calls), 466k launches 3.0s | ~85% of wall stuck in 3 API buckets | chunk handoffs cuda:2→3→4 go **D2H+H2D via host** (0.94GB each way, no P2P) — must fix to enable overlap |

**Decode @16k dense path (50.5 ms/tok traced, ~43 untraced):**

| fact | number | implication |
|---|---|---|
| devices busy | **0 busy 28.3%** / 1 busy 71.7% / never 2+ | 14+ ms/tok is pure dispatch air even in eager |
| per-token dispatch | **3,655 kernels, 388 memcpys, 99 streamSyncs, 81 graphLaunches**; CPU API ≈ 16 ms/tok | F1 (fixed) erases most; llama.cpp does 1 launch/GPU |
| per-layer bookkeeping | per layer per token: 1× **4B D2H readback**, ~1.3× 256B D2D, 1× 1152B D2D (latent row), 1× 128KB D2D | scalar readbacks survive D5's .item() fix; would also break graph capture — bundle into F1/F8 |
| dense latent attention | cuBLAS picks **cutlass_80 (sm80-gen) f16 GEMMs** on Blackwell, ~4/layer/tok, ~2.7ms/tok on cuda:1 | F3 fused kernel target confirmed |
| cuda:3 (4090) | 8× FP32 `ampere_sgemm` per token (1/layer) | F9 applies to decode too |
| cuda:4 (3090) tail | 3.3ms/tok busy for 2 layers + lm_head; `exl3_gemm` 160us/call | tail placement / F8 head quant nibble |

**Re-ranked plan given the above plus the 2026-07-05 F7 results:**
1. **F7 pipeline overlap** — delivered/promoted for 16k and 32k. Next F7 work is validation at 64k/128k, not more front-segment graph experiments.
2. **F9: BF16 tensorop fallback for non-SM120 cards** — cheap, ~15% of prefill GPU time in the old nsys trace, and it shrinks the two devices that pace F7's overlap ceiling.
3. **F6: lead with the MoE half** (`exl3_moe_kernel`/`exl3_mgemm`), not the reconstruct half (5%). Keep the ncu gate before writing kernels.
4. **Decode:** F5 MTP is the biggest user-visible path to llama.cpp-like effective tok/s; F2b/F4/F8 are raw-decode cleanup. Do not spend more time on F1 graph variants or the current F3 attention kernel.

---

## 0c. F1+F2 post-delivery audit (2026-07-04 late) — decode plan re-ranked AGAIN

F1 and F2 are delivered; combined decode gain @16k hybrid is 23.05 → **25.22**
tok/s — far below this doc's original "~40–50 after F1+F2" row. A fresh nsys
audit (traces `GLM/logs/nsys_f2_gemv_8k_dense_graphed.*`,
`GLM/logs/nsys_f2_gemv_16k_hybrid.*`; experiment_result.md entry
"2026-07-04 15:30") shows **the delivered items are performing exactly at
their kernel-level promise — the original trajectory was wrong, not the
implementations:**

- The trajectory's F1 row (+12–19 tok/s) was built on the "14 ms/tok dispatch
  air" figure that the 08:40 A/B disproved (profiler inflation; real air in
  the dense-graphed config is ~2.3 ms/tok). Decode was always kernel-bound.
- F2's whole-model effect matches its bucket sizes: hybrid 16k kernel GPU time
  36.2 → 31.9 ms/tok, wall 43.4 → 39.65 ms/tok. Nothing is missing.

**Decode budget @16k hybrid, post-F2 (unprofiled wall 39.65 ms/tok = 25.22 tok/s):**

| bucket | ms/tok | next lever |
|---|---:|---|
| single-B GEMV (`exl3_gemv` + standalone Hadamards) | 9.8 | F2b Hadamard fusion (~−1.2) |
| routed MoE GEMV (`exl3_gemv_mgemm` + had/reduce) | 8.0 | F2b (~−0.8) |
| genuine dispatch/scheduling air (eager hybrid path) | ~7.7 | F4 / paged-cache graphing / F8 |
| attention einsum (`Kernel2` + dot + softmax) | 6.1 | **F3 current variant failed**; only revisit if V-decompress is fused too |
| all other kernels (elementwise, norms, gather, rope…) | 7.9 | mostly irreducible; F8 nibbles |

**Two quantified engineering follow-ups found by the audit:**
1. **The routed-expert GEMV does not engage under the segment graph.**
   `model_ls.py:522` disables BC during capture (default
   `GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC=0`), so the raw Python `ext.exl3_mgemm`
   path runs — it has no `EXL3_GEMV_BSZ1` gate. Dense/graphed configs leave
   ~3 ms/tok on the table (mgemm 11.2 vs 8.0 via GEMV). Fix: gate the raw
   Python mgemm calls in `block_sparse_mlp.py`/`mlp.py` on the GEMV wrapper,
   or re-test `CAPTURE_BC=1` now that the BC path runs GEMV kernels.
2. **Unfused Hadamards ate half of the single-B gain**: 980 `had_hf_r_128`
   calls/tok = 1.25 ms/tok that `exl3_gemm` used to do in-kernel; effective
   single-B speedup is 1.12× in hybrid vs 1.28× for the GEMV kernel alone.
   Fusing input/output Hadamards into the GEMV kernels (F2b) recovers ~2
   ms/tok across both paths.

GEMV kernels on the Pros already run at ~55–60% of DRAM BW — further in-place
GEMV tuning has ≤1.7× kernel headroom with diminishing returns. **F3 was
implemented and profiled after this audit; the current fused-attention variant is
not a win** (see F3 status below). Work order for decode is now: air removal
(F4/paged-cache/F8) → F2b Hadamard/raw-mgemm cleanup → F5 MTP, with any future
attention work gated by a per-layer microbench that beats cuBLASLt and preferably
fuses `out_pv @ wv_b` too. Realistic non-MTP ceiling is lower than the old
34–36 tok/s estimate until a better attention/V-decompress kernel exists.

Hardware note (user, 2026-07-06): the final RTX 3090 has arrived and the GPU
setup is complete. Placement/EP optimization is no longer blocked by missing
hardware, but still treat it as a dedicated future item (**F10: placement/EP
re-balance on the 8-GPU rig**) rather than mixing it into kernel work: re-run
autosplit/topology sweeps, consider expert-parallel MoE, and move the
lm_head/tail off the slowest card when explicitly working on F10.

Cache note (user, 2026-07-06): after MTP is finished, relook the cache design as
a dedicated item (**F11: cache architecture relook**). The MTP verifier work has
shown that the current paged-cache + MLA side-state split is awkward for safe
branch/restore semantics. Do not block MTP on a cache rewrite, but be willing
to move to a better cache model later if it better serves speculative decode,
branching, rewind, and long-context operation.

---

## F1. Per-segment CUDA graphs for decode (the llama.cpp launch-overhead fix)

> **STATUS UPDATE 2026-07-04 late: F1 follow-up attempt did NOT unlock the
> expected speedup.** Commit `632e043` implemented/probed the two obvious fixes
> suggested by the earlier nsys trace:
>
> 1. **Pinned staged inter-segment hidden transfer** for non-P2P links
>    (`GLM_DECODE_SEGMENT_GRAPH_PINNED_XFER`, default on).
> 2. **BC MLP capture experiments** via new native entrypoints
>    `BC_GatedMLP::run_bsz1_capture` and `BC_BlockSparseMLP::run_bsz1_capture`,
>    plus an escape hatch to run selected devices eager
>    (`GLM_DECODE_SEGMENT_GRAPH_EAGER_DEVS`).
>
> Results are logged in `GLM/experiment_result.md` entry
> **"2026-07-04 08:00 +08 — F1 attempted fixes"**. Key numbers:
>
> | config | L | decode | quality |
> |---|---:|---:|---|
> | raw BC capture + pinned | 8k | 29.90 tok/s | coherent |
> | raw BC capture + pinned | 16k | 27.35 tok/s | coherent |
> | eager cuda:0 + graph rest | 8k | 29.82 tok/s | coherent |
>
> The 16k result is effectively tied/slightly below the dense reference
> (**27.37 tok/s**), so **no quality-gated speed win** and no best-table update.
>
> Important correction to the earlier hypothesis: the "pre-warm BC then capture
> child graph launch" path is not a free win in this codebase. Directly calling
> `run_bsz1` during outer capture invalidates stream capture, so commit `632e043`
> added raw-kernel capture entrypoints. That path is correct but slower on full
> GLM: `GLM/probe_f1_segment_timing.py` measured cuda:0 at **28.0 ms/tok** and
> total per-device GPU time at **50.5 ms/tok**. In other words, raw BC capture
> removes the nested-capture problem but loses the BC bsz1 fast path advantage.
>
> **RESOLVED 2026-07-04 (fresh nsys A/B, post-632e043): F1 is correctly
> implemented and there is NOTHING LEFT TO REMOVE.** Traces
> `GLM/logs/nsys_f1_graphed_8k_postfix.*` vs `GLM/logs/nsys_f1_eager_8k_ref.*`
> (experiment_result.md entry "2026-07-04 08:40"). Graphed decode @8k: wall
> 34.8 ms/tok, GPU busy 32.4 ms/tok (93%), 159 launches/tok (eager: ~1,770),
> 0 syncs, memcpy GPU time 0.15 ms/tok. Decode is **GPU-kernel-bound**:
> exl3_mgemm 11.0 + exl3_gemm 10.4 ms/tok (M=1 trellis GEMVs = 66% of GPU
> time), attention einsum ~5 ms, elementwise/norms ~5 ms. The BC fast path is
> a red herring: eager-BC and graphed-BC-disabled run identical kernels at
> identical us/call — BC only saves CPU launches, which the outer graph
> removes anyway. The earlier "14 ms/tok dispatch air" was ~5 ms nsys
> profiler inflation of eager launches + hybrid-stack work where the segment
> graph never engaged; real dense-config air was ~2.3 ms/tok.
>
> **Do NOT profile or benchmark F1 variants further.** Keep the graph code:
> it becomes necessary (not just neutral) once F2/F3 shrink GPU time below
> the ~8–10 ms/tok eager CPU dispatch. Effort goes to **F2 first (66% of
> decode GPU time), then F3**. The production-hybrid gap (23.05 vs 27.37
> dense-iso) is ~7 ms/tok generator/indexer air + ~4 ms/tok indexer GPU work
> — F4/paged-cache-graphing territory, tracked separately.

**Priority: resolved / keep code, no further tuning.** Decode is
kernel-bound, not launch-bound; F1's headroom was mismeasured.

**Evidence:** dense decode wall 33.6 ms/tok vs ~18 ms/tok of actual GPU work;
llama.cpp erases the same overhead with one graph launch per token per GPU.

**Implementation idea:**
1. The placement is `kind: ls` (layer split) — **no NCCL inside a segment**, so
   each per-GPU segment (`forward_ls` over its layer range) is a pure
   single-stream kernel sequence → graphable. Inter-segment device-to-device
   copies stay eager.
2. Capture one graph per (segment × length-bucket). The only shape that changes
   during decode is the KV length; bucket it (e.g. every 1k or 2k tokens, same
   trick as `_glm_indexer_tail_graphed`) and index into a small graph cache.
   Re-capture on bucket rollover.
3. Static I/O: give each segment fixed input/output tensors (hidden state in a
   pinned slot); the generator copies into the slot, launches graph, copies out.
   The contig latent cache (`GLM_MLA_SINGLE_SEQ_CONTIG_CACHE`) makes cache
   pointers stable — start there; paged-cache graphing can come later.
4. Precedent to copy from: `_b12x_decode_graphed` (2.7× per-call, bit-identical)
   and `_glm_indexer_tail_graphed` (length-bucketing already proven).
5. Prereq already landed: `.item()` sync elimination (`_cache_seqlen_host`,
   5980cf8). Audit for any remaining CPU readbacks inside the capture region
   (graphs cannot capture them) — the 177 residual syncs/token are pipeline
   inter-segment copies + generator scheduling, i.e. OUTSIDE segments, fine.
6. Start with a single-segment prototype on the mini model
   (`GLM-5.2-exl3-mini-4layer-idx6`, single GPU), verify **bit-identical greedy
   output vs eager**, then scale to 5 segments.

**Validation:** mini-model bit-identical gate → full-model 16k fast-iterate run
vs 23.05 hybrid / 29.74 dense-only. Also verify crossing a length bucket
mid-generation stays coherent.

**Risk:** allocator instability under capture — use a dedicated capture pool
(`torch.cuda.graph` pool arg); MoE top-k indices are data-dependent but
shape-static, which graphs allow (same kernels, different values — this is why
llama.cpp can graph MoE too).

---

## F2. mmvq-style M=1 quantized GEMV for the EXL3 trellis (K=2/3)

> **STATUS 2026-07-04: DELIVERED (Track B, commits daa29b0…7a7607c) and
> audit-verified.** 16k hybrid decode 23.05 → **25.22 tok/s** (+9.4%),
> quality-gated. Kernel-level 1.3–1.7× confirmed in-model: routed MoE bucket
> 11.2 → 8.0 ms/tok, single-B bucket 10.9 → 9.8 ms/tok (Hadamard-unfusion
> overhead — see §0c). Remaining F2 work is **F2b**: (a) fuse the pre/post
> Hadamards into the GEMV kernels (~2 ms/tok), (b) gate the raw Python
> `ext.exl3_mgemm` path on GEMV so dense/graphed configs stop missing the
> routed-expert win (~3 ms/tok dense-iso). Do F2b after F3 and air removal —
> it is smaller than both.

**Priority: 2 (stacks with F1; the kernel-quality half of the llama.cpp gap).**
**Expected: 1.15–1.25× standalone; more of it becomes visible after F1 removes
dispatch noise.**

**Evidence:** at M=1 the cooperative `exl3_gemm` runs waves/SM 0.77–1.0, 33%
warps active, 6–12% tensor utilization. llama.cpp's `mmvq` saturates SMs with a
purpose-built matvec: quantize the activation vector to int8 once, keep weights
in quantized blocks, accumulate with `dp4a`/`dp2a` integer dots.

**Implementation idea (two tracks — try A, fall back to B):**
- **Track A — revive `exl3_gemv`:** the dormant kernel
  (`exllamav3/exllamav3_ext/quant/exl3_gemv.cu:37`, bound at `bindings.cpp:103`)
  already does single-row matvec with the same trellis decode. It is hardcoded
  `bits=4, cb=0`. Template-instantiate K∈{2,3,4}, cb=1 (mcg), wire into the
  dispatch at `exllamav3/modules/quant/exl3.py:119` for `rows==1`, autotune
  block/split-K per (K, N-shape) like the existing gemm autotuner.
- **Track B — new M=1 kernel, mmvq-inspired:** grid = output-column blocks ×
  split-K; each threadblock decodes its trellis tile straight into registers,
  dots against a **shared-memory-resident activation vector** (the whole 6144-dim
  x fits in smem), warp-reduces, atomically adds split-K partials. Skip tensor
  cores entirely at M=1 — scalar/`dp4a` FMA on 170 SMs beats an under-fed mma.
  Optional llama.cpp trick: pre-quantize x to int8 with one per-vector scale and
  do integer dots (activation quant error at 8 bits is negligible next to
  2.27 bpw weights) — halves the smem/register traffic.
- Cover the MoE expert path too: the fused bsz1 MoE matvecs
  (`exl3_mgemm`) are the other half of decode GEMM time; same kernel shape,
  batched over the 8+1 active experts in one launch (llama.cpp's `mul_mat_id`
  analog — one launch for all experts, not 9).

**Validation:** kernel-level A/B (us/call vs `exl3_gemm` at M=1 for each layer
shape) on mini model, allclose vs reference dequant matmul, then full-model 16k
fast-iterate. Graph-compatible by construction (no host reads).

**Risk:** trellis decode is sequential within a 16-weight block — make the block
the per-thread work unit (it already is in `exl3_dq.cuh`), so no new serialization.

---

## F3. Dense MLA decode attention kernel for [H=64, qk=576, v=512]

> **STATUS 2026-07-04: DELIVERED but NOT PROMOTED (commit `f73096d`).**
> Correctness, mini-model fused-vs-torch generation, and CUDA graph capture
> passed, but the full 16k fast-iterate run lost speed: **25.22 → 23.87 tok/s**
> (prefill unchanged, generation coherent). Post-hoc nsys trace
> `GLM/logs/nsys_f3_llama_16k_hybrid.sqlite` explains the miss: F3 reduced
> `Kernel2` cuBLASLt time by ~96 ms over the decode phase, but added ~186 ms of
> `glm_mla_attn_*` kernels. On the 6000 Pros, the baseline was roughly four
> `Kernel2` calls/layer/token at ~20 us each; F3 still leaves two `Kernel2`
> calls for V-decompress and adds ~109 us/layer fused attention + ~4.4 us/layer
> reduce. So the custom kernel is slower than the cuBLASLt score/PV calls it
> replaces, and the implementation does not remove `out_pv @ wv_b`. Keep the env
> gate default-off; do not continue this variant unless a new design first wins a
> per-layer microbench and fuses the V-decompress path too.
**Priority: closed for current implementation (default off). Future attention work is lower priority than air removal/F2b unless it includes V-decompress fusion.**
**Original expected: 2–4 ms/tok on the dense path; disproven by the post-F3 profile above.**

**Evidence:** dense latent attention is unfused torch ops: `pf_attn` 4.4 +
`pf_vdec` 2.6–3.1 + `pf_oproj` 2.1 ms/tok; flash split-KV alternative measured
at 8.3% warps active. llama.cpp runs one templated kernel
`flash_attn_ext_mma_f16<576,512>` (`fattn.cu:183`) for exactly this shape.

**Implementation idea:**
- Single decode-attention kernel: Q [64,576] stays resident (64×576×2B = 72 KB,
  fits smem); stream the BF16 latent cache [L,576] in tiles; online softmax;
  accumulate out [64,512] in registers/smem. Split-KV across threadblocks with a
  small second-pass merge kernel (this is what llama.cpp's ncols templates do).
- **Study, don't guess:** two prior in-repo attempts (scalar + tiled
  `GLM_FUSED_MLA_ATTN`) were correct-but-slower. Before writing code, read
  llama.cpp's `fattn-mma-f16.cuh` for the 576-dim tiling/occupancy choices
  (KQ stride, ncols1/ncols2 split, cp.async pipelining) and port the structure,
  not the idea.
- Fold the V-decompress into the epilogue if cheap: out_pv [64,512] @ wv_b is a
  small GEMM; even leaving it separate, killing the [H,1,L] score
  materialization + separate softmax + PV kernels is the win.
- Also applicable to gather decode (attends over 2048 gathered rows — same
  kernel with L=2048 fixed, even easier).

**Validation:** allclose vs torch path on mini model at 4k/16k, then full-model
16k fast-iterate (current hybrid decode target 27.00). Must be graph-capturable.

---

## F4. ~~Amortized DSA indexer decode scoring (`index_topk_freq=4`)~~ — rejected

**Priority: 4 (cheap, targets long-context decode decline specifically).**
**Expected: flattens gather decode 13.3→~17+ @128k; ~zero effect ≤16k (dense path).**

> **STATUS 2026-07-10: REMOVED.** Commit `648205b` misread layer-frequency
> metadata as token-frequency metadata. `GLM_IDX_AMORTIZE=2/4` reused stale
> target selections across generated positions, unlike SGLang/vLLM. Do not
> revive this work item; optimize fresh per-token scoring/top-k instead.

**Correction:** the original interpretation was wrong. `index_topk_freq: 4`
and `index_skip_topk_offset: 3` encode which layers are full versus shared;
they do not sanction cross-token reuse in normal target decode.

**Historical rejected implementation idea (do not implement):**
- Add `GLM_IDX_AMORTIZE=4`: cache `dsa_topk` per layer; recompute on tokens
  where `(pos - offset) % freq == 0`, else reuse the cached selection (the
  indexer K-cache append still happens every token — it's cheap; only
  score+topk is skipped). Keep the existing every-token path as `=1`.
- Selection staleness is bounded by design (3 tokens); optionally always append
  the newest ~4 positions to the reused selection so fresh tokens are visible
  (cheap concat, stays ≤ topk+4 rows for the gather).
- Interacts with F1: skipped-token decode becomes a slightly different graph —
  either bucket graphs by (recompute? yes/no) or leave indexer outside the
  captured segment initially.

**Validation:** 64k or 128k fast-iterate (bench command in AGENTS.md 128k
entry), decode tok/s + coherence vs the 17.09/13.29 baselines. Quality gate
matters here: compare `unique/max_run` and eyeball the continuation.

---

## F5. MTP layer: quantize + wire for self-speculative decode

**Priority: 5 (biggest effective-throughput multiplier; independent of F1–F4).**
**Expected: 1.5–2× *effective* decode tok/s on top of everything above.**

**Evidence & plan already written:** `GLM/MTP_Quant.md` — the MTP/NextN layer
(`model.layers.78`: eh_proj, enorm/hnorm, shared_head.norm + one full MLA+MoE
block) was **not included** in the body quant; the doc explains how to quantize
it standalone and patch it in without re-quanting the body.

**Implementation idea:**
1. Follow MTP_Quant.md: build an `mtp` model class in
   `exllamav3/architecture/glm5_moe_dsa.py`, quantize layer 78 alone (it's one
   layer — fast), append tensors to the existing quant dir.
2. Runtime: after each accepted token, run the MTP head on (last hidden, next
   embedding) to draft 1 token (depth-1 to start; `index_share_for_mtp_iteration`
   says the indexer selection is shared, so no extra indexer cost). Verify draft
   with the main model's next step — standard EAGLE/MTP accept/reject loop in
   the generator.
3. Start greedy-only (accept iff argmax matches) — simplest correct scheme and
   matches our benchmarking. Acceptance rate on self-drafted MTP heads is
   typically 60–80% → 1.5–1.8× effective.
4. Keep it OFF for benchmark comparability except in explicitly-labeled runs
   (report both raw and effective tok/s).

**Validation:** effective tok/s + exactness (greedy accept/reject preserves the
main model's output distribution by construction — verify token-identical vs
non-MTP greedy at 16k).

**Risk:** generator surgery (two forwards in flight per step) touches the same
scheduling code F1 graphs — coordinate: land F1 first, or develop MTP on the
eager path and graph later.

---

## F6. Prefill: in-tile dequant GEMM (kill `reconstruct_hgemm` materialization)

> **STATUS UPDATE 2026-07-04 (nsys @16k, chunk 2048): temper expectations and
> re-aim.** `reconstruct_kernel` (0.61s) + `nvjet` hgemm (0.79s) are only
> **~5%** of prefill GPU time — the materialization round-trip is NOT the
> whale at this chunk size. The whale is **`exl3_moe_kernel`: 6.0s = 23%**
> (9.1 ms/layer/chunk on the Pros, 14.3 ms on the 4090, 44.9 ms on the 3090).
> Lead with the MoE expert path (F6's `exl3_mgemm`/`tb_moe_experts` half, or
> ncu-tune `exl3_moe_kernel` itself); treat F6a reconstruct-fusion as a ~5%
> cleanup. The ncu Step 0 below stays mandatory.

**Priority: 6 (first prefill item; MANDATORY ncu profile before writing kernels).**
**Expected: unknown until profiled — potentially large; llama.cpp's mmq shows
the pattern works at 1158 tok/s pp8192.**

**Evidence (source-level, not yet profiled):** at rows>144
(`exllamav3/modules/quant/exl3.py:9` `AUTO_RECONSTRUCT_THRESHOLD`, `:141`)
every linear materializes the FULL FP16 weight to VRAM, then calls cuBLAS:
load trellis → write FP16 → re-read FP16 → matmul, per layer per chunk. Per
2048-token chunk that's a weight-sized round-trip llama.cpp never pays — their
`mmq.cu` dequantizes block-tiles into shared memory inside the GEMM loop.

**Implementation idea:**
- **Step 0 (required):** ncu on the full-model prefill path per the protocol in
  `HANDOVER_quant_speedup_ideas.md` §4.0: measure DRAM BW% and tensor% for
  `reconstruct` + `hgemm` + `exl3_mgemm` at chunk 2048. Decide:
  materialization-bound → this item; compute-bound → F6b below; occupancy-bound
  → neither, stop.
- **F6a (materialization-bound case):** extend `exl3_gemm` with large-M tile
  configs: per threadblock, dequant a [Ktile×Ntile] trellis tile into smem
  (the decoder already emits to registers — redirect to smem staging), then
  standard smem-tiled FP16 mma over the M dimension. Effectively "mmq for
  trellis". Raise/remove the 144 threshold where the fused path wins.
- **F6b (compute-bound case):** same kernel but dequant trellis→**FP8** tiles in
  smem and use SM120 FP8 `mma.sync` (verified present on this hardware) for 2×
  FLOPS. Weights stay 2.27 bpw in VRAM — this is the "narrow quant redesign"
  that's actually viable (native FP8 storage is VRAM-impossible).
- MoE prefill experts (`tb_moe_experts`, 5.7 ms/layer/chunk = ~28% of prefill)
  go through the same treatment via `exl3_mgemm`.

**Validation:** ncu numbers logged first; then 16k fast-iterate prefill vs
current promoted prefill target (16k: 1318 tok/s; 32k: 1424 tok/s), chunk-invariance gate, coherence gate.

---

## F7. Prefill: b12x sparse-extend kernel cost + pipeline overlap

> **STATUS UPDATE 2026-07-05: the MoE capture blocker is RESOLVED (commit
> `0614e58`, `F7_moe_kernel_handover.md` implemented). The prefill-MoE path is
> now graph-capturable (in-kernel tiling + capture-safe `scatter_add_` +
> dual-mode `tile_overflow`). Per-segment prefill graphs now CAPTURE
> successfully on medium10. The remaining work to get the F7 win is the
> b12x/indexer device-scalar machinery (cs / _glm_idx_kcache_len written to
> fixed-address device tensors before replay) + the §5 wavefront wiring in
> `model_segmented.py`. That work is fully specced in
> `GLM/F7_graph_handover.md` (read its ✅ banner + §4.2/§4.3/§5/§9). The
> MoE kernel work itself is DONE — do not re-touch `exl3_moe_kernel.cuh` /
> `block_sparse_mlp.py`.**

> **STATUS UPDATE 2026-07-04 (nsys): PROMOTED — pipeline overlap is the #1
> prefill lever.** The nsys concurrency histogram @16k shows exactly ONE
> device busy 94.3% of prefill wall (2+ busy: ~2%). Sum of per-device busy ==
> wall. Ceiling if fully overlapped = busiest device (cuda:1, 7.8s of 26.7s)
> → **~3.4× TTFT; 2–2.5× realistic** with pipeline ramp. This dwarfs the
> "17.6% unaccounted" estimate below. Prereqs measured in the same trace:
> chunk handoffs cuda:2→3→4 bounce **D2H+H2D through pageable host memory**
> (0.94 GB each way — no P2P on consumer cards), costing 9.3s CPU inside
> `cudaMemcpyAsync` + 10.7s in `cudaStreamSynchronize` (~75% of wall). Fix
> those with pinned staging + event chaining FIRST or the CPU cannot run
> chunks ahead. Same fix class as F1 effect #2 — build one shared
> "async segment handoff" utility for both.

**Status update 2026-07-05:** F7 pipeline overlap is **partly delivered and promoted** for 16k/32k via segmented tensor_p prefill pipeline. Do not continue the older full front-segment graph route: it produced bad generation. The safe deployment recipes are:

- 16k: `GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1`, reserve `16,16,5,2,2`, tensor_p YAML `GLM/glm5_2_placement_5gpu_f7_tensorp.yaml` → **1318 tok/s prefill**, decode **27.00 tok/s**, coherent.
- 32k native eager reference: `GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0 GLM_DECODE_SEGMENT_GRAPH=0`, reserve `8,8,4,1.5,2`, same tensor_p YAML → **1526.1 tok/s prefill**, decode **20.57 tok/s**, coherent (`unique=40 max_run=1`). Production segment-graph revalidation is pending.

**Still useful under F7:** validate/fix segmented-pipeline behavior at 64k/128k and keep improving async segment handoff/pinned staging if profiling shows host-bounce gaps. The exact no-pipeline 64k row is now validated; the 64k pipeline graph-off path currently segfaults before timing. The 128k row is still an older non-F7-pipeline reference.

**Do not re-litigate:** full 27/32-layer front-segment graph capture remains unsafe; graph-on at 32k loaded but had lower-quality/repetitive generation. Treat graphs as a per-length guarded optimization, not a default correctness-preserving lever.

---

## F8. Residual decode syncs + gather-decode polish (cleanup bucket)

**Priority: 8 (small, do opportunistically or bundle with F1).**

- **(nsys 2026-07-04)** per-layer per-token bookkeeping measured on the dense
  decode path: 1× **4-byte D2H readback per layer** (survived the D5 `.item()`
  fix — find it; it is also capture-hostile for F1), ~1.3× 256B D2D, 1× 1152B
  D2D (latent row append), 1× 128KB D2D. Plus 99 `cudaStreamSynchronize` and
  388 `cudaMemcpyAsync` per token (~7 ms/tok CPU just in those two APIs).
  Batch/preallocate these away or move them inside the F1 graphs.
- 177 `cudaStreamSynchronize`/token remain in pipeline inter-segment copies +
  generator event scheduling — replace with event-wait chains where possible
  (F1 reduces their relative cost anyway).
- `aten::empty/resize` ~68k/token on the sparse path — preallocate the gather
  workspaces (dsa_topk, gathered latent [2048,576], scores) once per bucket.
- Gather decode currently re-gathers rows every token; with F4's reused
  selection the gathered [2048,576] block itself is reusable for 3 of 4 tokens
  (append-only delta) — near-free once F4 lands.
- lm_head is the one genuinely BW-bound decode GEMM (87% DRAM, 8 bpw). A
  `head_bits: 6` requant of ONLY lm_head is a ~0.2–0.3 ms/tok nibble — measure
  KLD cost first; skip if quality moves at all.

---

## F9. BF16 tensorop fallback for non-SM120 devices (NEW 2026-07-04, from nsys)

**Priority: 3 for prefill (cheap, ~15% of prefill GPU time, and it shrinks the
devices that pace F7's overlap ceiling). Also touches decode.**

> **STATUS 2026-07-05: TF32 path DELIVERED/PROMOTED for 16k.** Commit work added `GLM_F9_NONSM120_MATMUL=tf32|bf16` plus aliases `GLM_F9_NONSM120_TF32=1` / `GLM_F9_NONSM120_BF16=1`, applied only to CUDA capability `<12` unless `GLM_F9_FORCE=1`. The promoted path is TF32 because it keeps fp32 outputs while allowing Ada/Ampere tensor-core matmuls. Streamed top-k selection passed on RTX 4090 with both TF32 and BF16 (`set_match=1.000000`, no duplicates). Full-model 16k quality also passed for both: TF32 = **1408.4 prefill / 27.41 decode**, BF16 = **1401.1 prefill / 27.70 decode**, both coherent `unique=41 max_run=1`. Keep TF32 as the default because BF16 slightly loses prefill for only a small decode gain.

**Evidence (nsys @16k, `GLM/logs/nsys_hybrid_16k.nsys-rep`):** the non-SM120
fallback paths (4090 = cuda:3, 3090 = cuda:4 — no b12x, no CuTeDSL indexer
kernels) run **FP32 SIMT GEMMs**: `ampere_sgemm_128x128_nn/tn` 2.56s on cuda:3
+ 1.72s on cuda:4, plus `cutlass_80_simt_sgemm ... align1` (align1 = worst-case
unaligned) — **~4.3s of 26.6s total prefill GPU time**. Result: the 4090 with
8 layers costs as much wall as a Pro 6000 with 27 layers; the 3090 with 2
layers + head costs half of a Pro with 32. In decode the same path shows up as
8× `ampere_sgemm` per token on cuda:3 (one per layer).

**Where it comes from:** torch matmuls in the indexer prefill scoring
([chunk, 32, T] float32 by design) and/or the dense latent fallback running in
fp32 on the non-SM120 branch. cuBLAS then picks SIMT sgemm since consumer
Ampere/Ada FP32 tensor paths need TF32/BF16 inputs.

**Implementation idea:** find the fp32 matmuls that execute on non-SM120 MLA
modules (grep the fallback branches in `mla.py` / indexer scoring for
`.float()`/fp32 buffers). Convert inputs to BF16 with fp32 ACCUMULATION
(`torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False`
semantics — accumulate in fp32, which cuBLAS BF16 GEMM does by default), or
at minimum enable TF32 for these matmuls. 4090/3090 BF16 tensorop is ~10×
SIMT FP32. Keep the score COMPARISON/softmax math in fp32 if that is where
the numerics live; only the big GEMM inputs need to narrow.

**Validation:** indexer selection equivalence on the mini model (top-k overlap
vs fp32 reference — selections are argsort-robust to small score noise, but
VERIFY, the positions-bug history says never assume), then fast-iterate prefill vs the current promoted target (16k: 1318; 32k if long-context: 1424; 64k if long-context: 475) + chunk-invariance gate + coherence. Also spot-check 128k (old 363) since tail layers on the old cards do more of the work there.

**Risk:** if the indexer score fp32 requirement is real (config
`index_head_dim`-scale dot products), BF16 inputs may perturb top-k borders;
measure overlap@2048 before benching speed.

---

## F10. Placement/EP re-balance on the final 8-GPU rig (UNBLOCKED — dedicated pass)

**Status: hardware complete as of 2026-07-06.** Final rig:
2× RTX PRO 6000 + 5090 + 4090 + 4× 3090. Placement/EP work is now unblocked,
but should be handled as its own experiment series after the current kernel
work, with pinned YAMLs and full prefill+decode+quality logging.

Current physical ordinal map after the final card install:
`0=RTX PRO 6000`, `1=RTX 3090`, `2=RTX 4090`, `3=RTX 3090`,
`4=RTX 3090`, `5=RTX 3090`, `6=RTX PRO 6000`, `7=RTX 5090`.
The old 5-GPU role order (Pro, Pro, 5090, 4090, 3090) now maps to
`CUDA_VISIBLE_DEVICES=0,6,7,2,1`; older masks such as `0,3,4,1,2` are stale
on the completed rig.

When unblocked, the measured facts to start from: the 4090/3090 tail paces
both prefill (F9 fp32-SIMT fallback makes the 4090 with 8 layers cost as much
as a Pro with 27) and the decode serial chain (lm_head on the 3090 =
1.75 ms/tok). Candidates: re-run autosplit/topology sweeps with the extra
24 GB, expert-parallel MoE across the 3090s, move lm_head off the slowest
card, shrink the per-segment handoff count.

**Theoretical layout sketch (2026-07-04, unvalidated — target batch 1 to low
single digit, PCIe-only, no P2P on consumer cards):**
- **Decode chain: Pro → Pro → 5090 → 4090 only; all 3090s OUT of the chain;
  lm_head on a fast card.** Batch-1 decode is a serial BW walk
  (wall ≈ Σ bytes/BW per device + hop latency); a 3090 layer costs ~2× a Pro
  layer and consumer hops pay the pinned-bounce. Weights ~209 GB do not fit
  on Pro+Pro+5090 (224 GB) with cache, hence the small 4090 tail. Expected
  ~+10% decode from placement alone (re-homes ~3–4 ms/tok of slow-card busy
  + one handoff).
- **3090s (4×24 GB): MTP draft head (F5) off the critical path; prefill-only
  expert-parallel MoE** (shard routed experts 4-way via the existing
  `exl3_mgemm` `min_index/max_index` split — comm amortizes over 2048-token
  chunks, aggregate ~3.7 TB/s expert BW; only sensible after F9); KV spill at
  128k; EP decode only at batch ≥~4.
- **Ruled out by latency arithmetic:** TP at this batch (2 all-reduces × 78
  layers over PCIe = 5–15 ms/tok) and EP for batch-1 decode (75 MoE layers ×
  30–60 us PCIe round trip > the GEMV time it saves).
- Likely needs **two placements** (concentrated decode vs spread prefill) or
  prefill-only participation flags, since placement is static at load.

**Variant B — higher-bpw quant using ALL cards (user's stated end state,
e.g. the existing 3.0 bpw body quant ≈ 279 GB; 3.5 bpw does NOT fit):**
- 8-segment layer split is unavoidable; allocate layers **proportional to
  device bandwidth, not free VRAM** (autosplit's VRAM-greedy default is
  decode-hostile: a 3090 layer costs ~2× a Pro layer per token). Thin slices
  (~4–8 layers) on each 3090; their spare VRAM absorbs off-critical-path
  state: 128k KV pages, MTP draft layer, gather workspaces.
- lm_head on a fast card; keep the Pro↔Pro hop adjacent (only P2P link —
  all consumer hops pay the pinned bounce).
- Roofline at 3.0 bpw (~15.4 GB active/tok): GEMV floor ~12–13 ms/tok ideal,
  ~18–22 ms at realistic 55–70% BW → **raw decode mid-20s tok/s ≈ today's
  speed at 3.0 bpw quality**. F5 MTP becomes mandatory for 40+.
- Batch ≥2–4 refinement: EP-shard the 3090-resident layers' routed experts
  4-way across the 3090s (`min_index/max_index` split) — a wash at batch 1
  (PCIe latency), a real win as batch grows; same machinery as prefill-EP.

**Variant C — PCIe switch (CONDITIONAL: user may buy a 1→5 PCIe switch;
cards behind it get low-latency card↔card P2P through the switch fabric,
shared upstream x16 to host):**
- **Prerequisite to verify BEFORE relying on this (or buying):** stock NVIDIA
  drivers block PCIe P2P on GeForce (3090/4090/5090) regardless of topology —
  only the Pros are unrestricted. Needs the patched open GPU kernel modules
  (large-BAR P2P patch) + `p2pBandwidthLatencyTest` confirmation. If P2P
  stays blocked, the switch buys ~nothing (still host-bounce).
- Layout: **"expert pod"** — 4× 3090 (+4090 optional) behind the switch,
  routed experts sharded 4-way; serial chain (attention/dense/shared/lm_head)
  stays on Pro→Pro→5090. Per MoE layer: 12 KB hidden in via upstream,
  scatter/gather inside the pod via switch P2P (~2–5 us hops), combined
  output back. ~20–30 us/layer round trip vs 40–120 us host-bounce.
- Guess at batch 1: ~5 ms/tok serial 3090 GEMV → ~1.3 ms parallel +
  ~1.5–2 ms comm, plus 3–4 chain handoffs deleted → **+2–4 ms/tok over
  Variant B** (~30 tok/s raw at 3.0 bpw). Main structural win is batch 2–8
  scaling (comm flat in batch, pod BW 3.7 TB/s scales) + prefill-EP + MTP
  drafting on the pod. Shared upstream x16 only hurts model load and prefill
  chunk traffic (24 MB/boundary/chunk) — tolerable.

---

## F11. Cache architecture relook after MTP (DEFERRED)

**Status: intentionally deferred until GLM MTP target verification is finished.**
Do not start this while the MTP verifier is still being brought up.

The MTP target-verifier work exposed a structural pain point: correctness-safe
branching currently requires snapshot/restoring both paged cache tensors and
module-local GLM MLA side state (`_glm_idx_kcache`, cached top-k/gather state,
b12x cache). A normal cache page copy was not enough for the sequential verifier
probe, and branching by block-table page produced incorrect layer-0 behavior.

After MTP lands, re-evaluate whether the current cache abstraction is still the
right fit for our workloads. The target outcome is not a speculative refactor;
it is a cache model that makes the operations we actually need explicit:

- cheap branch/fork from a prefix state for speculative verification
- exact rewind of accepted/rejected draft tokens
- unified ownership of MLA/DSA side caches instead of hidden module-local state
- graph-stable decode pointers where practical
- long-context paging that still supports sparse/gather and b12x paths cleanly

Possible directions to evaluate later:

- add a first-class speculative cache checkpoint object that captures paged KV
  tensors plus MLA/DSA side state
- move GLM MLA side caches under `Cache` ownership so page/copy/rewind semantics
  cover all target state
- separate serving-oriented paged cache from single-request benchmark/decode
  cache when that simplifies graph capture or branch/restore
- revisit block-table/page-branching semantics after understanding why the
  current page-1 clone failed the verifier from layer 0

Validation when this starts: reproduce the passing sequential verifier first,
then prove any new cache path gives exact token/logit identity for MTP verifier
branch/restore before measuring speed.

---

## Guardrails (apply to every item)

1. **One benchmark per change** at the current fast-iterate setting; usually 16k, but use 32k/64k when explicitly working placement or long-context scaling. Update
   AGENTS.md best-tables only on quality-gated wins.
2. **A speed number without coherent generation does not count.** Check
   `gen:` unique/max_run every run (the positions bug hid behind this).
3. Log every run in `GLM/experiment_result.md` (date, command, env flags,
   placement, prefill AND decode, gen quality, conclusion).
4. New prefill code must pass the chunk-invariance gate
   (`GLM/test_b12x_extend_correctness.py --max_chunk 1024` on the mini model).
5. Kernels should remain CUDA-graph-safe where practical (no host reads/synchronizes inside), but F1 graphing is not the primary speed lever after the 2026-07-04 audit.
6. Placement/EP work is allowed when the user explicitly asks. For current 2.25bpw, first try reserve/headroom changes before moving layers; for final 3.0bpw/extra-3090 setup, redo placement from scratch.
7. Mini model for iteration (`GLM-5.2-exl3-mini-4layer-idx6`, single Blackwell);
   full model for any claimed win.

## Expected trajectory (REVISED 2026-07-05 post-F7 64k validation)

The original table below over-promised F1 (+12–19 tok/s of "dispatch air" that turned out to be profiler inflation), and the 2026-07-04 revised table is now stale on prefill because F7 tensor_p placement already landed for 16k/32k/64k.

| stage | decode @16k | prefill @16k | prefill @32k | prefill @64k | basis |
|---|---|---|---|---|---|
| delivered F7 tensor_p placement + F2 GEMV | **27.00** hybrid / 27.37 dense-iso | **1318** | **1424** | **475** | measured, quality-gated |
| + F2b Hadamard fusion + mgemm GEMV cleanup | ~30–34 raw | — | — | — | remaining GEMV/small-kernel buckets |
| + F4/F8 gather/indexer cleanup | mostly long-context | — | — | helps 64k/128k decode | amortization/workspace cleanup |
| + F5 MTP (1.5–1.8× effective) | **~45–60 effective** | — | — | — | acceptance-rate typical |
| + F9 BF16 fallback | small decode help | — | — | re-test 64k/128k | non-SM120 FP32 SIMT evidence |
| + F6 MoE-kernel work | — | further, ncu-gated | further, ncu-gated | further, ncu-gated | MoE prefill bucket |

llama.cpp raw decode parity (47 tok/s) probably requires F5 MTP/speculation on this mixed PCIe placement; the raw non-speculative path is more likely to top out in the low/mid 30s unless a new fused attention/V-decompress design wins.

### Original trajectory table removed from guidance

The original Fable trajectory table (`today 23 decode / 585 prefill`, `+F1 graphs ~35–42`, `+F5 MTP ~70–95`) is obsolete after the F1 audit and F7 tensor_p pipeline results. Use the revised table above only.
