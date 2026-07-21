# ktransformers + SGLang — DSA / MLA approach vs ours

Date: 2026-07-01
Sources:
- `ktransformers` cloned to `/mnt/nvme2n1/gallama2/work/ktransformers` (v0.6.3.post1)
- `sglang` cloned to `/mnt/nvme2n1/gallama2/work/sglang` (shallow, commit a7390b1)
- SGLang DSA backend: `python/sglang/srt/layers/attention/dsa/`

---

## TL;DR

1. **ktransformers does NOT implement MLA or DSA at all.** It is a **CPU MoE-offload
   framework** (AMX/AVX512/BLIS, NUMA-aware). For GLM-5.2 it delegates *all* attention to
   **SGLang's `nsa`/`dsa` attention backend** (the real reference). So the meaningful
   comparison is **SGLang DSA+MLA vs our latent-MLA + b12x DSA**, not ktransformers.
2. SGLang runs GLM-5.2 with **fully absorbed latent MLA** (cache only the 576 latent,
   `kv_b` folded into `o_proj`) in **FP8 with inline per-128-group scales** — the *exact*
   shape we labeled "absorbed is DEAD". They ship it in production FP8. Our breakage may be
   a *uniform-scale* artifact, not absorption itself. **This is the single biggest thing to
   re-examine.**
3. Lots of cheap, proven kernel tricks to borrow (FP8 P→V dot, skip-topk early exit, decode
   partial+combine, dual-stream cache store, un-concatenated q_nope/q_rope, NaN guards).
4. From ktransformers specifically: **CPU MoE expert offload with dynamic GPU-resident
   expert subset** — directly attacks our stated 3090-MoE-slow bottleneck (MLA/DSA stay on
   GPU, only experts get offloaded).

---

## 1. What ktransformers actually is

- `kt-kernel/` = CPU MoE kernels (`operators/moe_kernel/`, AMX/AVX2/llamafile backends),
  plus a CPU MLA kernel (`operators/mla-tp.hpp`, NUMA-sharded TP MLA) used for *CPU-side*
  DeepSeek attention in the old CPU-infer mode.
- Repo-root `ktransformers.py` + `archive/kt-sft/` = the legacy heterogeneous scheduler.
- For GLM-5.2 ("Day0 support", README line 20) the supported path is: **launch SGLang with
  `--attention-backend nsa` + KT MoE offload flags** (`--kt-cpuinfer`, `--kt-num-gpu-experts`,
  `--kt-enable-dynamic-expert-update`, `--kt-expert-placement-strategy uniform`,
  `--kt-gpu-prefill-token-threshold`). See `doc/en/kt-kernel/GLM-5.2-Tutorial.md`.
- Attention/KV-cache/quantization model code lives **in SGLang** (`third_party/sglang` is an
  empty submodule pointer; the real code is the pip `sglang` / the cloned repo).

So: **ktransformers contributes nothing to MLA or DSA for GLM-5.2.** It is purely a MoE
offload layer underneath SGLang. The interesting code is SGLang's.

---

## 2. SGLang DSA+MLA architecture (the real comparison)

Files: `python/sglang/srt/layers/attention/dsa/` (`dsa_indexer.py` 2386 LOC,
`tilelang_kernel.py` 2590 LOC, `quant_k_cache.py`, `triton_sparse_mla.py`, etc.)

### 2a. MLA is fully absorbed-latent (same as b12x's target contract)
- KV cache stores the **576-dim latent**: 512 nope (`kv_lora_rank`) + 64 rope (`qk_rope`).
- **MQA**: 1 KV head, broadcast to 64 query heads. V = the nope latent **reused as V**
  (absorbed V = kv_b's V-part folded into `o_proj`). See `triton_sparse_mla.py`: `kv_main`
  is used for BOTH the `qk` dot and the `pv` dot.
- q is kept **un-concatenated** as `(q_nope[512], q_rope[64])` through the kernel — avoids a
  pointless concat.
- This matches b12x's `MLA_NOPE_DIM=512 / MLA_ROPE_DIM=64 / MLA_Q_DIM=576` exactly, and the
  576-per-token latent cache we are building.

### 2b. KV cache byte layout = FlashMLA FP8 inline-group-scale
`quant_k_cache.py` / `quantize_k_cache_separate`:
```
per token: [ fp8_e4m3 nope(512) | fp32 scales(4 groups × 4B = 16) | bf16 rope(64 dims = 128B) ]
         = 528 + 128 = 656 bytes/token/layer   (latent, MQA)
```
- **Per-128-element FP8 group scales, inline-packed** next to the fp8 bytes. rope stays bf16
  (too short / angle-sensitive to quantize).
- This is byte-identical in spirit to b12x's "ARBITRARY_FP32 inline group scale" e4m3 layout.
- **Implication for us:** our FINDINGS.md concluded *"absorbed MLA / b12x is DEAD for the
  quant — 7.4× logit-std divergence from precompute-absorption weight compounding."* SGLang
  ships fully-absorbed FP8 every day for DeepSeek-V3/V4 and GLM-5/5.2. The likely
  difference is **per-group (128) inline scales vs whatever scale scheme broke for us**, and
  whether we tried to *precompute-absorb weights into a single fp8 tensor* (compounding
  error) vs SGLang keeping `kv_b` materialized and only quantizing the *latent cache*.
  **Re-examine before writing off absorption.**

### 2c. DSA indexer = FP8 fused MQA logits → topk(2048)
`dsa_indexer.py: forward_indexer` + `tilelang_kernel.py: fp8_index` / `fp8_paged_mqa_logits`:
- Indexer K is a **separate FP8 cache** (`index_k`, 128-dim index head, own fp8+scale
  buffer, `page_size=64`). Stored via `fused_store_index_k_cache`.
- Score = fused grouped FP8 GEMM `fp8_index(q_fp8, q_scale, k_fp8, k_scale)` → MQA logits
  (deep_gemm / tilelang). Analog of our `minimax_m3_indexer` / b12x `fused_indexer`.
- topk via pluggable backend (`dsa_topk_backend.py`): `sgl-kernel.fast_topk_v2` /
  torch / flashinfer. GLM `index_topk=2048`.
- **Cheap win: `_should_skip_logits_computation`** — if `seq_len <= index_topk`, skip the
  whole score+topk and just take every block. Free for short-context correctness tests.
- Indexer broadcast across TP ranks (`SGLANG_DSA_TOPK_BROADCAST`) — compute topk on rank0,
  broadcast indices. Avoids redundant topk.

### 2d. Sparse attention over the selected topk
- **Prefill (extend):** `triton_sparse_mla_fwd` — per-query flash-attn over gathered topk KV,
  FP8. Two notable tricks:
  - **FP8 P→V dot:** `p_fp8 = (p * fp8_max).to(fp8)` then `pv = dot(p_fp8, kv_main)/fp8_max`.
    Softmax probs ∈ [0,1] so scaling to fp8 range is numerically safe; the PV GEMM runs in
    fp8 (half the FLOPs/tensor-core throughput of bf16).
  - Reuses `kv_main` (nope latent) as V — only possible because MLA is absorbed.
- **Decode:** **partial + combine** two-kernel strategy
  (`sparse_mla_fwd_decode_partial[_fp8]` + `sparse_mla_fwd_decode_combine`). Partial writes
  `(O, lse)` per topk-group tile; combine does the log-sum-exp merge. Decode is
  memory-bound, so splitting into many small parallel tiles (grid =
  `seq_len × N_GROUPS`) beats one fused kernel. Both bf16 and fp8 variants exist.
- **NaN guards:** `m_safe = where(m_new==-inf, 0, m_new)` before `exp` (avoids
  exp(-inf+inf)=NaN on all-masked rows); `l_safe = where(l_i==0, 1, l_i)` for empty topk.
  Cheap correctness insurance our kernels should copy.

### 2e. Dense (non-sparse) MLA path
- Separate MLA backend (FlashMLA / `triton_decode/triton_mla_kernels_decode_fused.py`,
  3059 LOC). DSA is layered *on top* of MLA; you can run dense MLA (`--attention-backend
  triton`/flashmla) and ignore DSA — same conclusion we reached in FINDINGS §6 ("DSA is an
  optimization, not a correctness requirement").

### 2f. Engineering: CUDA graph + dual stream + CP + MTP
- **Piecewise / breakable CUDA graph** with custom-op + split-op registration so the
  data-dependent indexer can be captured inside the decode graph. This is the big decode-TTFT
  enabler (our `GLM_B12X_DECODE_GRAPH` is a narrower version).
- **Dual stream:** `alt_stream` overlaps the KV/index_k cache **store** with q-projection
  compute. Free latency hide if a spare stream exists.
- **Context parallel (CP)** for long-prefill indexer (`_get_topk_ragged_with_cp`).
- **MTP precompute:** `dsa_backend_mtp_precompute.py` builds shared metadata once, copies to
  N backends for multi-step speculative decode.
- `indexer.weights_proj` LoRA incompatibility handling under graph (a sharp edge to remember).

---

## 3. Differences vs our approach

| Aspect | Ours (latent MLA plan) | SGLang DSA |
|---|---|---|
| MLA form | latent (cache 576, **kv_b materialized per-token**) | **fully absorbed** (kv_b folded into o_proj, V=nope latent reused) |
| KV quant | (TBD; latent path chosen partly because absorbed broke) | FP8 e4m3 + **per-128 inline group scales**, rope bf16 |
| Absorption status | declared DEAD on the quant (logit-std 7.4× off) | ships in prod FP8 — **contradicts our "dead" verdict** |
| DSA indexer | `minimax_m3_indexer` + b12x `fused_indexer` (SM120) | tilelang/deep_gemm FP8 MQA + `fast_topk_v2`, skip-topk early-exit |
| Sparse attn | b12x `sparse_mla_decode/extend` (SM120) | triton (prefill) + tilelang partial/combine (decode), FP8 P→V |
| Decode kernel | single fused b12x | **partial+combine** (better parallelism, memory-bound decode) |
| Slow GPUs (SM86/89) | generic fallback, ~30× slower MoE | n/a (assumes homogeneous TP) — **our PP/mixed-GPU is our edge** |
| MoE on weak GPUs | layer placement (PAUSED) | not their problem; **ktransformers offloads to CPU** |
| Graph capture | `GLM_*_DECODE_GRAPH` flags (narrow) | piecewise/breakable graph + split-ops (general) |

---

## 4. Ideas worth borrowing (ranked)

**High value, cheap:**
1. **Per-128-group inline-scale FP8 latent cache** (`528+128` byte layout). Re-test absorption
   with this exact scheme before accepting "absorbed is dead". Our breakage smells like a
   scale-precision / precompute-compounding issue, not absorption per se.
2. **Skip-topk early exit** when `ctx ≤ index_topk` — trivial, helps short-context correctness
   runs.
3. **NaN guards** (`m_safe`, `l_safe`) in every flash kernel.
4. **Un-concatenated q_nope/q_rope** into the kernel — free concat removal.
5. **Dual-stream KV/index_k store** overlapped with q-proj — free latency hide.

**Medium value, real work:**
6. **FP8 P→V GEMM in sparse prefill** (`p*fp8_max → fp8 dot → /fp8_max`). Halves the PV
   tensor-core cost; safe because softmax∈[0,1]. Port to our triton/b12x extend kernel.
7. **Decode partial+combine** two-kernel split if our single decode kernel underutilizes SMs
   at batch=1 / small topk occupancy.
8. **Indexer broadcast from rank0** under TP (compute topk once, broadcast) — only useful if
   we ever run TP attention, not PP.
9. **Piecewise/breakable CUDA graph** generalization of our decode-graph flags for capturing
   the indexer.

**Strategic (different direction):**
10. **ktransformers CPU MoE offload** — the one genuinely different idea from ktransformers.
    Keep only a hot subset of the 256 experts on GPU (`--kt-num-gpu-experts`), offload the
    rest to CPU RAM, **dynamically swap** experts based on router (`--kt-enable-dynamic-
    expert-update`, uniform placement). This directly targets our documented bottleneck
    (3090 MoE layers ~30× slower than 6000 Pro). MLA/DSA stay on GPU; only experts move.
    Caveat: needs big CPU RAM + many CPU threads (their tuned config = 96 threads, 2 pools);
    our rig's CPU side is untested. Worth a spike *after* MLA correctness lands, not before.

---

## 5. What to actually do next (suggested)

1. **Before anything else:** re-run the absorption numerical test using the **FlashMLA
   per-128-group inline-scale FP8 layout** (copy `quant_k_cache.py`'s scheme) instead of
   whatever produced the 7.4× divergence. If logit-std matches, "absorbed is dead" is
   superseded and we get the 57× cache win + b12x fast path for free. Log in
   `experiment_result.md` either way.
2. Grab the FP8 P→V trick + NaN guards into our triton sparse-extend kernel.
3. Add skip-topk early exit to the DSA indexer for short ctx.
4. Keep ktransformers' CPU-MoE-offload idea on the shelf for the 3090-MoE problem (separate
   spike, post-correctness).

---

## File pointers (for future sessions)
- SGLang DSA backend root: `work/sglang/python/sglang/srt/layers/attention/dsa/`
- Sparse MLA prefill (FP8 P→V trick): `dsa/triton_sparse_mla.py`
- Decode partial+combine: `dsa/tilelang_kernel.py` → `sparse_mla_fwd_decode_partial[_fp8]`, `..._combine`
- KV layout: `dsa/quant_k_cache.py` → `quantize_k_cache_separate`
- Indexer fwd + skip-topk: `dsa/dsa_indexer.py` → `forward_cuda`, `_should_skip_logits_computation`, `forward_indexer`, `fp8_index`
- ktransformers MoE offload (kt-kernel): `work/ktransformers/kt-kernel/operators/moe_kernel/`
- ktransformers CPU MLA (legacy, NUMA): `work/ktransformers/kt-kernel/operators/mla-tp.hpp`
- GLM-5.2 launch recipe (SGLang+KT): `work/ktransformers/doc/en/kt-kernel/GLM-5.2-Tutorial.md`
