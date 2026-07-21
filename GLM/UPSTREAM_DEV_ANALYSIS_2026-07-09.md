# Upstream `origin/dev` Impact Analysis for GLM-5.2

**Date:** 2026-07-09
**Author:** analysis by the pi assistant (grounded in actual diffs, not speculation)
**Purpose:** Permanent record so this analysis is never redone. Decides which upstream
`turboderp-org/exllamav3` `origin/dev` changes are worth adopting for the GLM-5.2
(`GlmMoeDsa`, 744B MoE + MLA + DSA) stack, and which to skip.

---

## TL;DR / Decision

**Do NOT do a blanket merge of `origin/dev`.** The merge base is old
(2026-06-14) and both branches rewrote the same GEMV/MoE/attn kernels, so a full
merge is a high-effort, high-regression-risk reconciliation — not a fast-forward.

GLM already carries the highest-impact bsz-1 optimizations locally
(expert pointer-list GEMV `exl3_gemv_mgemm_gr_grouped`, b12x MLA, DSA gather,
segment CUDA graphs). Most upstream additions either **overlap with existing
GLM-local work**, **target other architectures** (Qwen3.5 delta-net, standard
paged-attn serving), or are **future-useful only** (cache compander at 128k+).

**Adopt (selectively, cherry-pick):**
1. 🥇 **RMSNorm fused residual-in** (`ddd9a99`) — cleanest win, near-zero conflict.
2. 🥈 **MoE routing-gate GEMV (bsz1) + improved warp-reduce topk** (`d0d21bb`) —
   new for GLM (your `EXL3_GEMV_BSZ1` covers expert matmuls, *not* the routing
   gate); GLM's 256-expert topk is genuinely more expensive than typical MoE.
3. 🥉 **MoE dynamic ticket scheduler** (`d5e4361`) — batched/fused MoE path;
   helps GLM **prefill** load-balance imbalanced expert token counts.

**Evaluate later (A/B only, not free):**
- New QTIP-style GEMV (`485fa6c`) — redundant with your existing GEMV; may be
  better-tuned. A/B before adopting.
- `mgemm_n_threshold` (`9a1f0d0`) — tuning knob for the MUL1 int8 path.
- Cache cubic compander (`84c3900`) — only relevant at 128k+ INT latent cache.

**Skip (no GLM benefit or active hazard):**
- New Triton paged-attn + dispatch/block-table caching (`aa0f766`, `b95ac18`,
  `b086c5b`, `19cb8f1`) — GLM uses latent MLA + DSA gather, not paged KV; attention
  is graph-captured so dispatch caching is moot.
- GatedDeltaNet / conv1d / GatedRMSNorm / slot-tensor-cache (`3037604`,
  `61323f3`, `f15cb4c`, `688d260`) — Qwen3.5/delta-net; GLM is MLA, irrelevant.
- Remove/disable mgemv (`95a99dd`, `7b01fc5`) — **zero benefit, naming-collision
  hazard** with your production `exl3_mgemv_int8` (MUL1 int8-GEMV).

---

## 1. Scope of the upstream changes

- **Remote:** `origin` = `https://github.com/turboderp-org/exllamav3.git` (upstream)
- **Previous tip (last sync):** `2f297e4`
- **New tip:** `aa0f766` (2026-07-08 19:39 +0200)
- **New commits:** 18, +5,604 / −2,755 lines, 121 files

### Commit list (newest first)

| SHA | Date | Summary |
|-----|------|---------|
| `aa0f766` | 07-08 | New Triton paged-attn kernel |
| `84c3900` | 07-08 | Cache: efficient quant packing, cubic compander ≈ Lloyd-Max, quant test scripts |
| `485fa6c` | 07-08 | Add GEMV kernel (QTIP-style, auto-dispatched from exl3_gemm) |
| `d0d21bb` | 07-07 | MoE routing: improved warp-reduce topk, dedicated routing GEMV bsz1, hgemm-before-device-guard fix |
| `b95ac18` | 07-08 | Attn: cache block tables for rectangular batches |
| `b086c5b` | 07-08 | Attn: cache dispatch backend selection per block |
| `19cb8f1` | 07-08 | Attn: custom kernel to de-interleave q, g tensors |
| `688d260` | 07-08 | recurrent_util: slot tensor cache |
| `ddd9a99` | 07-07 | RMSNorm: fused residual-in kernel variant, low-input-dim block size |
| `3037604` | 07-08 | GatedDeltaNet: Qwen3.5 split-tensor BC, bsz1 path, fused decode + B/A gemv |
| `f15cb4c` | 07-08 | GatedRMSNorm: graph boilerplate |
| `61323f3` | 07-07 | conv1d: CUDA kernel |
| `9a1f0d0` | 07-07 | Add `mgemm_n_threshold` (INT8 mode) alongside `mgemm_K_threshold` |
| `95a99dd` | 07-07 | Remove mgemv kernel entirely (no improvement measured) |
| `7b01fc5` | 07-07 | Disable mgemv, fix dangling workspace ptr, preserve TC shmem carveout in exl3_gemv_int8 |
| `d5e4361` | 07-06 | MoE: dynamic ticket scheduler (replaces round-robin) + dynamic group sizing |
| `e82c1cf` | 07-06 | Split extension into mode compilation units (build only) |

---

## 2. Divergence from GLM branch (the conflict reality)

**Merge base:** `c5d9c657966ffeeaa9353f0cc899f18629da4a13` (2026-06-14 18:56 +0200)
**GLM HEAD at analysis time:** `31a9a51` (branch `glm5.2-mtp-allocator-fix`)

Per-file change counts vs merge base (`+add/-del` on HEAD side, then upstream side):

| File | GLM HEAD | upstream | Conflict |
|------|---------|----------|----------|
| `modules/block_sparse_mlp.py` | **+832/−202** | +20/−7 | 🔴 yes |
| `exllamav3_ext/routing.cu` | 0/0 | +115/−54 | 🟢 clean (GLM untouched) |
| `exllamav3_ext/routing.cuh` | 0/0 | +4/−2 | 🟢 clean |
| `exllamav3_ext/quant/exl3_gemv.cu` | +758/−57 | +192/−72 | 🔴 yes |
| `exllamav3_ext/quant/exl3_gemv.cuh` | +57/−2 | +26/−1 | 🔴 yes |
| `exllamav3_ext/quant/exl3_gemv_kernel.cuh` | **+473/−293** | **+342/−297** | 🔴 dual rewrite |
| `exllamav3_ext/quant/exl3_moe.cu` | +19/−14 | +37/−17 | 🔴 yes |
| `exllamav3_ext/quant/exl3_moe_kernel.cuh` | +78/−58 | +58/−27 | 🔴 yes |
| `modules/attn.py` | **+1067/−9** | +66/−6 | 🔴 yes |
| `modules/attention_fn/dispatch.py` | +2/−1 | +33/−11 | 🟡 minor |
| `modules/rmsnorm.py` | 0/0 | +30/−1 | 🟢 clean |
| `exllamav3_ext/quant/exl3_gemv_int8.cu` | **+1883/−0** | +342/−0 | 🔴 yes + naming hazard |
| `exllamav3_ext/quant/exl3_gemv_int8_kernel.cuh` | 0/0 | +1224/−0 (new) | 🟡 new file |

**Key hazard:** `exl3_gemv_kernel.cuh` is a near-complete rewrite on BOTH sides
(GLM −293, upstream −297 of a ~400-line file). Merging = manual kernel
reconciliation. `exl3_gemv_int8.cu` has GLM's **+1883-line MUL1 int8-GEMV port**
colliding with upstream's restructure, AND a same-name symbol collision
(upstream removed `exl3_gemv_int8` mgemv; GLM has a **different**
production `exl3_mgemv_int8` for MUL1).

---

## 3. Benefit analysis (ranked, with ADOPT decision)

GLM workload: **bsz-1 high-context decode + batched prefill**, MoE(256 experts,
8/token, sigmoid+noaux_tc), MLA latent (q_lora 2048 / kv_lora 512) + DSA sparse
gather, MTP draft.

| # | Upstream change | GLM benefit | Est. size | Conflict | **Decision** |
|---|---|---|---|---|---|
| 🥇1 | **RMSNorm fused residual-in** (`ddd9a99`) | Fuses `x+=y; norm(x)` → one fewer full hidden-state R/W pass + one fewer launch per norm. GLM has **156 RMSNorms** (78 layers × 2). | small decode, bigger prefill | 🟢 Low (GLM rmsnorm.py: 0 changes) | ✅ **ADOPT** |
| 🥈2 | **MoE routing GEMV bsz1 + warp-reduce topk** (`d0d21bb`) | (a) GLM has 256 experts → topk-8-from-256 reduce is genuinely heavier than typical MoE; better warp reduce helps. (b) Fused gate GEMV via transposed `gate_tensor_t` is **new for GLM** — your `EXL3_GEMV_BSZ1` covers expert matmuls, *not* the routing gate (6144→256). | minor decode | 🔴 High (routing.cu clean, but block_sparse_mlp.py GLM +832) | ✅ **ADOPT (selective)** |
| 🥉3 | **MoE dynamic ticket scheduler** (`d5e4361`) | Batched/fused MoE path only (group_size = SMs/expert). Helps GLM **prefill** load-balance imbalanced expert token counts. Decode (bsz-1) uses `exl3_gemv_mgemm_gr_grouped`, unaffected. | moderate at short-ctx prefill; small ≥32k (attention dominates) | 🔴 High (exl3_moe_kernel.cuh both restructured) | ✅ **ADOPT (prefill only, low priority)** |
| 4 | **New QTIP-style GEMV** (`485fa6c`) | **Redundant** with GLM's `ext.exl3_gemv` (single-row linears) + `exl3_gemv_mgemm_gr_grouped` (experts). Upstream's is auto-dispatched from `exl3_gemm` (no env flag), may be better-tuned. | only via A/B; possibly marginal | 🔴 Very high (dual kernel rewrite) | 🟡 **A/B first** |
| 5 | **`mgemm_n_threshold`** (`9a1f0d0`) | Extra N-dim dispatch threshold for INT8 mode → tuning knob for GLM's MUL1 int8 path. | minor tuning | Medium | 🟡 **Evaluate** |
| 6 | **Cache cubic compander** (`84c3900`) | GLM cache already latent-compressed (kv_lora 512) + has b12x FP8 latent cache. INT compander targets a *different* (paged FP8 KV) format. | future-only (128k+ INT latent compression) | Medium | ⏸️ **Later** |
| 7 | New Triton paged-attn + dispatch/block-table caching + de-interleave (`aa0f766`, `b95ac18`, `b086c5b`, `19cb8f1`) | GLM = latent MLA + DSA gather, **not** paged KV. Attention is graph-captured → dispatch caching moot. Triton kernel irrelevant to MLA/DSA backends. | none | 🟡 dispatch.py minor | ❌ **SKIP** |
| 8 | GatedDeltaNet / conv1d / GatedRMSNorm / slot-tensor-cache (`3037604`, `61323f3`, `f15cb4c`, `688d260`) | Qwen3.5 / delta-net architecture support. GLM is MLA, does not use it. | none | n/a | ❌ **SKIP** |
| 9 | **Remove/disable mgemv** (`95a99dd`, `7b01fc5`) | **Zero benefit, real hazard.** Upstream removed *their* `exl3_gemv_int8` mgemv. GLM has a **same-named-different** production `exl3_mgemv_int8` (MUL1 int8-GEMV). | none (negative if it collides) | 🔴 naming collision | ❌ **SKIP / guard** |
| 10 | Split extension into compile units (`e82c1cf`) | Build-time only — faster incremental compile. No runtime effect. | dev cycle only | Low | 🟢 **Nice-to-have (build)** |

---

## 4. Why the wins are small for GLM (rationale)

GLM has already paid for the expensive bsz-1 optimizations locally:
- **Expert GEMV:** `exl3_gemv_mgemm_gr_grouped` (pointer-list M=1 GEMV for routed
  MoE experts, gate/up/down) — upstream has no pointer-list equivalent; their new
  GEMV is single-weight only.
- **Single-row Linear GEMV:** `ext.exl3_gemv` behind `EXL3_GEMV_BSZ1` covers
  q_a/q_b/kv projections/o_proj/dense-MLP/lm_head — upstream's auto-dispatch GEMV
  duplicates this.
- **MLA/DSA backends:** b12x SM120 latent decode + FP8 cache, DSA gather decode,
  F7 tensor_p segmented prefill pipeline, indexer streaming top-k — none of this
  exists upstream; the Triton paged-attn work is orthogonal.
- **Decode is graph-captured** (`GLM_B12X_DECODE_GRAPH`, `GLM_DECODE_SEGMENT_GRAPH`,
  `GLM_IDX_DECODE_GRAPH`) — so per-call CPU-dispatch savings upstream targets are
  largely already neutralized in GLM.

The only genuinely *new* upstream levers for GLM are: the routing-gate GEMV +
256-expert topk reduce (decode), the MoE prefill ticket scheduler (prefill), and
the RMSNorm residual fusion (both). All are small-to-moderate.

---

## 5. Recommended action plan (priority order)

1. **Cherry-pick `ddd9a99` (RMSNorm fused residual-in)** first.
   - Near-zero conflict (GLM `rmsnorm.py` unchanged; only upstream +30/−1).
   - Take `rmsnorm.py` + the `ext.rms_norm_res_in` ext symbol + transformer-block
     wiring to pass `residual_in`.
   - Verify: `GLM/bench_step3_decode_vs_ctx.py --lengths 16384`, check decode
     tok/s uplift and that generation stays coherent.
2. **Selective routing GEMV + topk** (`d0d21bb`).
   - Take `routing.cu` + `routing.cuh` wholesale (GLM untouched there → clean).
   - Manually port the `gate_tensor_t` lazy-transpose + the extra arg into GLM's
     `block_sparse_mlp.py` `routing_dots` / `routing_std` bsz-1 branch (GLM file
     is heavily customized, so do this by hand, not by cherry-pick).
   - Verify at 16k decode.
3. **MoE prefill ticket scheduler** (`d5e4361`) — only if short-context TTFT
   matters; defer until the 3090 rig stabilizes (placement work is PAUSED per
   AGENTS.md). The attention/indexer dominates prefill at 32k+, so the MoE
   scheduler win shrinks at the contexts GLM actually targets.
4. **Do NOT** rebase the MUL1 int8 port (`exl3_gemv_int8.cu` +1883) onto
   upstream's restructure as a side-quest — that is a dedicated project.

### Verification gates (per AGENTS.md)
- Always measure **prefill AND decode** (never decode-only).
- Gate on **coherent generation**, not just speed (the indexer positions bug hid
  behind exactly this).
- Use the fast-iterate setting (16k sparse, `CUDA_VISIBLE_DEVICES=0,6,7,2,1`) and
  compare against the current best (16k: 1399.5 prefill / 27.29 decode tok/s).
- Log every A/B in `GLM/experiment_result.md`.

---

## 6. How to reproduce this analysis

```bash
git fetch origin
git log --oneline 2f297e4..aa0f766          # the 18 new commits
mb=$(git merge-base HEAD origin/dev)        # c5d9c657...
git diff --numstat $mb HEAD -- <file>       # GLM-side changes vs base
git diff --numstat $mb origin/dev -- <file> # upstream-side changes vs base
git show <sha> -- <file>                     # inspect a specific commit
```

Key facts that make this analysis valid (so it doesn't need redoing):
- GLM uses `BlockSparseMLP(router_type="dots")` → upstream `routing_dots` changes
  apply directly. Confirmed: `exllamav3/architecture/glm5_moe_dsa.py`.
- GLM local GEMV is pointer-list for experts (`exl3_gemv_mgemm_gr_grouped`),
  distinct from upstream's single-weight GEMV. Confirmed:
  `exllamav3/exllamav3_ext/quant/exl3_gemv.cuh`.
- GLM MLA calls `attn_dispatch` (mla.py:1035,1066) but only on dense-fallback
  paths; main attention is b12x/DSA-gather, not paged KV.
- GLM has `exl3_mgemv_int8` (production MUL1) ≠ upstream's removed
  `exl3_gemv_int8` mgemv — same family name, different symbol.

---

# Addendum 2026-07-10: `aa0f766..b737db9` (FA2 → Triton completion, 18 commits)

Upstream finished replacing flash-attn 2 with its own Triton/C++ attention stack.
FA2 and xformers are now **optional** (removed from `requirements.txt`); the Triton
decode/prefill kernels lead the dispatch order (upstream measured them faster than
FA2 on Ampere/Ada/consumer Blackwell; `EXL3_PREFER_FA2=1` restores FA2 for A/B).

### Commit list (newest first)

| SHA | Summary |
|-----|---------|
| `b737db9` | DFlash module removed; FA2 made optional dependency |
| `7f0215d` / `588e7c6` | SlidingAttention: Triton SWA kernel + C++/graph path (replaces FA2) |
| `a82cafa` | Remove xformers requirement |
| `946c704` | `env_vars.md` docs |
| `f2240dc` | **int8 mode default (mul1 only), attn BC/graph default on** |
| `52b47f0` | Fix excessive Triton recompiles over seqlen |
| `374ac60` | Attn C++/graph path (`bc_attn.py`) for bsz ≤ 4, q_len ≤ 16 |
| `91404f4` | MLP BC/graph without fused up/gate (int8 mode) |
| `68d1eaf` | Keep mgemm enabled with int8 + mcg codebook |
| `c20c1fd` `b15d0bb` `30c0c86` `2d5e2c5` `69ca2a5` | Graph boilerplate: quant_cache_paged, rope, rms_norm, deinterleave_qg, mul_sigmoid |
| `0f3d34d` | **CUDA driver-API helpers + AOT Triton cubin wrapper (`TritonKernel`); graph wrapper can patch Triton kernel nodes at replay** |
| `e69b817` | Fuse quantized-cache dequant into attn kernel; hybrid bitfield/bitplane qcache |
| `178984a` | Fix missing includes |

### Impact on GLM-5.2

1. **Production hot path unaffected.** GLM decode/prefill is latent MLA
   (b12x SM120 FP8, DSA gather, torch-chunked qsub prefill, TV kernels) — none of
   it routes through `attn_dispatch`'s generic backends. The FA2→Triton switch
   changes only debug/decompressed/dense-fallback paths.
2. **No native 576 fast path.** All new Triton paged kernels hard-require
   power-of-two `head_dim ≤ 512` (`triton_paged.py`), including the fused
   quantized-cache variant (dispatch gate: `dim <= 512 and _is_power_of_2(dim)`).
   576 = [c_kv 512 | rope 64] still only matches `fn_bighead_scalar_attn`
   (scalar CUDA fallback, q_len < 8, already in our tree). GLM already caches the
   native 576 latent (fp16 engine cache / b12x 656B FP8) — upstream adds nothing here.
   The `_paged_attn_splitdv_kernel` structure (separate BLOCK_DV accumulator) is a
   good **template** for a real MLA Triton kernel (K = 512+64 two-block load,
   V = first 512 of K), if we ever replace the qsub torch-matmul prefill fallback.
3. **`0f3d34d` graph node patching is the interesting one.** Patching kernel-node
   launch params in an instantiated graph via the driver API (incl. driver-captured
   Triton cubin nodes, identified by CUfunction handle) is exactly the mechanism
   class our seggraph sparse-replay open item needs (per-step cs / sel-count into
   replayed graphs without the rolled-back shared-device-state protocol). Worth
   reading `graph.cu` + `triton_kernel.cpp` before designing the sparse
   device-scalar protocol.
4. **FA2 can be dropped as a dependency** once merged/cherry-picked — one less
   build headache on the SM120 rig.
5. **Defaults changed upstream** (`f2240dc`, new `InferParams` in `config.py` with
   `EXL3_INT8_GEMV` default on, `EXL3_MGEMM_K_THRESHOLD=6`, `EXL3_MGEMM_N_THRESHOLD=8192`):
   upstream now defaults to what GLM's MUL1-int8 work does locally, but with
   *their* int8 path — the `exl3_gemv_int8` naming-collision hazard from the main
   analysis still applies. Any future merge must reconcile these defaults.

**Decision:** unchanged — no blanket merge. Add to the evaluate list:
`0f3d34d` (graph patching, read before sparse seggraph protocol design) and
`68d1eaf`/`InferParams` thresholds (compare against local MUL1-int8 dispatch).
Everything else in this range: SKIP (SWA/DFlash/qcache-paged are other-arch or
paged-KV-only).
