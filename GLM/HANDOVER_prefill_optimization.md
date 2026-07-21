# GLM-5.2 — Prefill optimization handover

**Created:** 2026-06-26; **UPDATED 2026-06-26 (b12x fused sparse PREFILL DONE + VALIDATED; fused prefill indexer-SCORE kernel CORRECT but slower than cuBLAS — see NEXT LEVER BELOW for the reframed options).**
**Branch/worktree/env:** `glm5.2-phase1`, `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`,
env `exl_glm` (`/home/remichu/miniconda3/envs/exl_glm/bin/python`, CUDA 13.2 / torch 2.12.1+cu132).
**Prerequisite done:** the `exl_glm` ext is rebuilt for **sm_86/89/120** (was sm_120-only) so the
3090/4090 can hold layers. See `GLM/experiment_result.md` 2026-06-26 entries.
**Read first:** this file's "👉 CONTINUE HERE" section (immediately below), then
"STATUS", then `GLM/experiment_result.md` (last entry = 2026-06-26 "b12x fused sparse
PREFILL"), then `GLM/FINDINGS.md`.

---

## 👉 CONTINUE HERE — the next task for a fresh session

**You are a fresh session.** The fused prefill indexer-SCORE kernel was IMPLEMENTED
and is CORRECT (bit-exact selection at all T) but is **5x SLOWER** than the torch
cuBLAS einsum with naive CUDA tiling, and the lever is fundamentally
constant-factor (~1.5x ceiling), NOT the O(N) fix needed for flat prefill.
**Read the 2026-06-26 "Fused prefill indexer SCORE kernel" entry in
`GLM/experiment_result.md` FIRST** — it has the full analysis. Summary:

### What's done (don't redo)
- b12x fused sparse PREFILL (`forward_cache_latent_b12x_extend`, `GLM_MLA_B12X_EXTEND=1`)
  — DONE, validated (1.43x-2.38x prefill).
- **Fused prefill indexer-SCORE CUDA kernel** (`glm_idx_prefill_score` in
  `exllamav3/exllamav3_ext/glm_idx.cu`; wrapper `_glm_indexer_prefill_score_kernel`
  in `mla.py`; gated `GLM_IDX_PREFILL_SCORE_KERNEL=1`, default OFF; debug
  `GLM_IDX_PREFILL_SCORE_DEBUG=1`). CORRECT: bit-exact selection at all T
  4k-32k (`mask_agree=True`, `set_match=1.0`, 100% greedy match @4k). Committed.
  Tests: `GLM/test_prefill_score_kernel.py` (unit), `GLM/test_prefill_score_minimodel.py` (e2e).
  **Key gotcha discovered:** GLM threads `positions` as a SCALAR `[1]=cs` (NOT
  per-token [s]); the wrapper expands it to [s] to match torch's block-causal broadcast.

### Why the fused indexer-score kernel is NOT the flat-prefill fix
- `pf_idx` is **O(N^2)** (scores every query x every key). Fusing the relu+wp
  epilogue only removes the `[s,nH,T]` materialization CONSTANT (~1.5x ceiling),
  NOT the O(N^2).
- The torch einsum is ALREADY optimal cuBLAS (~15ms/step @32k, ~9 TFLOP,
  compute-bound; K=128 + fp32-no-tensor-cores). bf16/fp16 collapse selection
  (set_match 0.08-0.58); TF32 same speed + perturbs order. fp32 is REQUIRED.
- b12x already has the engineered version: `b12x/attention/indexer/fused_indexer.py`
  + `contiguous_kernel.py` (persistent CTAs + tiled radix topk, never
  materializes scores) — but uses a paged FP8 K-cache layout vs GLM's contiguous FP32.

### NEXT LEVER — pick ONE (the real flat-prefill win is option 3)
1. **Triton fused kernel** (tl.dot + fused relu/wp epilogue, auto-tiling): best
   shot at the ~1.5x ceiling; Triton 3.7.1 available. Moderate effort, modest payoff.
2. **Integrate b12x fused indexer** (contiguous path) — engineered version; needs
   a K-cache layout bridge (paged FP8 132-byte rows <-> contiguous FP32 [T,hd]).
3. **Algorithmic fix (the ONLY true O(N) flat-prefill lever):** make the INDEXER
   SELECTION itself sub-O(N^2) — block-sparse / approximate / sliding-window
   indexer so it doesn't score every key. Largest effort, highest payoff (this is
   what makes hundreds-of-k context feasible). Investigate what HF/b12x allow here.

---

## (Original CONTINUE HERE below — kept for the kernel DESIGN CONTRACT, now implemented)

### 👉 ORIGINAL CONTINUE HERE — the next task for a fresh session

**You are a fresh session. Read this section, then do the task it describes.**
Everything above the line is context. The previous lever (b12x fused sparse PREFILL,
commit `2b7e9a4`) is DONE and validated — do NOT redo it. Pick up the NEXT LEVER
below.

### What's already done (don't redo)
- b12x fused sparse PREFILL (`forward_cache_latent_b12x_extend`, `GLM_MLA_B12X_EXTEND=1`)
  replaces the O(N²) prefill attention with a fused O(N·k) gather. Validated
  bit-close on the minimodel + 1.43x–2.38x prefill on the full model (4k→32k).
  See the STATUS section below for the numbers and the correctness crux.
- Decode (`GLM_B12X_DECODE_GRAPH`, `GLM_IDX_SCORE_KERNEL`, `GLM_IDX_SCORE_GRAPH`) is
  unchanged by that work and stays as-is.

### The task: fuse the PREFILL indexer score (`pf_idx`)

The fused MLA kernel killed the O(N²) *attention*, but **producing the top-k
selection** is still O(N²): `_glm_indexer_forward` (`exllamav3/modules/mla.py:1549`, the
`s>1` / non-graphed torch branch at line ~1631) computes the full `[s, nH=32, T]` score
tensor via `einsum("shd,td->sht")` (line 1634) + relu + `einsum("sh,sht->st")`
(line 1643). Profiler
(`GLM/profile_prefill.py`): `pf_idx` is now **38%→45%→58% at 4k→16k→32k and grows
with context** (per_tok 28→24→36 µs). It is the dominant remaining prefill cost
and the reason prefill still falls 511→223 tok/s across 4k→32k. Fixing it makes
prefill cost ~flat with context (the hundreds-of-k user goal).

**The fix = a prefill analogue of the decode `GLM_IDX_SCORE_KERNEL`.** The decode
kernel (`_glm_indexer_score_kernel`, ~mla.py:1477; CUDA
`exllamav3/exllamav3_ext/glm_idx.cu::glm_idx_score_kernel`) scores ONE query token
against all T cache slots in a single launch, writing `[T]` scores (no
`[1,nH,T]` materialization) and is CUDA-graphable with no length bucketing (T via
a device int32 pointer). The prefill version generalizes to `s` query tokens
(`s` = chunk size, up to `--max_chunk` = 512):
- decode: `q [nH,hd]`, `wp [nH]`, out `[T]` (one query).
- prefill: `q [s,nH,hd]`, `wp [s,nH]` (per-query weights), out `[s,T]`, with a
  **per-query causal mask** `t > cs+i → -inf` (`positions[i] = cs+i`).

**Read these first to understand the exact contract before coding** (don't guess):
1. `exllamav3/exllamav3_ext/glm_idx.cu` — the decode kernel (one block per cache
   slot `t`, `nH` warps per block, each lane does `hd/32` dot elements; warp 0
   folds weighted relu'd scores; `t>=T → -inf`). grid = `max_tokens` (constant
   → graphable). Note the bit-stability property: each `t` scored independently,
   no cuBLAS, no padding → identical `[0,T)` for any buffer width.
2. `exllamav3/modules/mla.py::_glm_indexer_score_kernel` (line ~1477) — the Python
   wrapper + CUDA-graph capture pattern (mirror it).
3. `exllamav3/modules/mla.py::_glm_indexer_forward` (line 1549) — the current
   torch prefill scoring path (the `else` branch at line ~1631: einsum 1634 +
   relu + wp einsum 1643 + causal mask + topk). The math you must reproduce:
   `index_scores[i,t] = Σ_h w_{i,h}·relu((q_{i,h}·kc_t)·scale)`, causal-masked
   `t>cs+i → -inf`, then eager `topk` per query row (topk is graph-unsafe, stays
   eager — same as decode).

**Design choice to decide (don't pick silently):** grid layout. Two options —
  (a) `grid=(max_tokens, s)` — one block per `(t, query)`; cleanest, most
      parallel, but launches `s·max_tokens` blocks (512·32k = 16M at 32k — fine
      for occupancy, check launch overhead).
  (b) `grid=(s)` — one block per query, each loops over T (matches decode's
      per-t independence most closely; reuse the decode inner loop).
Either is bit-stable (each `(i,t)` independent). Pick one and say why.

### Plan + validation (AGENTS.md discipline — minimodel bit-exact first)
1. **Profile/confirm** — run `GLM/profile_prefill.py` with `GLM_MLA_B12X_EXTEND=1`
   at 4k/16k/32k to see `pf_idx` dominate (sanity: matches the 38→58% curve).
   → verify: `pf_idx` is the top prefill region.
2. **Write the CUDA kernel** (`exllamav3/exllamav3_ext/glm_idx.cu`, new
   `glm_idx_prefill_score_kernel` + C wrapper; register in `bindings.cpp`).
   Generalize the decode kernel to `s` queries + per-query `wp` + causal mask
   (pass `cs`/`positions` so each block knows its query's cutoff). Rebuild ext:
   `CUDA_HOME=/usr/local/cuda-13.2 TORCH_CUDA_ARCH_LIST="8.6;8.9;12.0"` with all
   GPUs visible (the cached build is in `~/.cache/torch_extensions/py312_cu132`).
   → verify: kernel compiles + loads.
3. **Wire it** — new `_glm_indexer_prefill_score_kernel` in mla.py (mirror
   `_glm_indexer_score_kernel`); call it from `_glm_indexer_forward` in the
   `s>1` branch when `GLM_IDX_PREFILL_SCORE_KERNEL=1` (new flag, default off);
   keep eager topk. Gate on SM120 (the ext is sm_86/89/120 so it runs
   everywhere, but the speed win is SM120; non-SM120 tail layers keep torch).
   → verify: minimodel runs, no crash.
4. **Minimodel bit-exact** — the new kernel's `[s,T]` index_scores must match
   the torch einsum path's to within FP32 reduction-order noise (a few ulp),
   AND the resulting topk SELECTION must match (selection is what feeds the MLA
   kernel). Compare via `GLM/test_b12x_extend_correctness.py` + a debug hook
   (mirror `GLM_B12X_EXTEND_DEBUG`). Greedy tokens must stay bit-close / non-
   degenerate. → verify: selection identical, tokens bit-close.
5. **Minimodel profiler** — `pf_idx` should drop from 58%@32k to a small share
   and stop growing ~8x per 8x context. → verify: `pf_idx` per_tok flat.
6. **Full-model coherence + speed** — `GLM/test_b12x_extend_correctness_full.py`
   (non-degenerate) then `GLM/bench_step3_decode_vs_ctx.py +GLM_MLA_B12X_EXTEND=1
   +GLM_IDX_PREFILL_SCORE_KERNEL=1`; compare prefill tok/s to the 2026-06-26
   snapshot (511/438/335/223 at 4k/8k/16k/32k — expect flatter). Record BOTH
   prefill and decode. → verify: prefill up + flatter, decode unchanged.

### Known risks
- **VRAM at 32k+**: the torch path's `[s,nH,T]` tensor is the OOM risk the kernel
  removes; the kernel writes only `[s,T]`. But `s` (chunk) queries still each
  need a `[T]` output row — `[512, 32k] float = 64 MB`, fine. Watch the packed
  SM120 GPUs (cuda:0/1/2 in the 5-GPU placement).
- **`wp` is per-query** in prefill (decode is s==1 so `wp` is one row). The
  decode kernel reads `wp[h]` from a `[nH]` half tensor; prefill needs
  `wp[i,h]` from `[s,nH]`. Update the kernel signature + the per-query weighting.
- **topk stays eager** (graph-unsafe) — do NOT try to graph the topk.

### Run commands (env: `exl_glm`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`)
```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
# minimodel (single SM120, cuda:0): bit-exact correctness target
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD \
  GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
  GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
  exl_glm/python GLM/test_b12x_extend_correctness.py -L 4096 --decode 64 --max_chunk 512
# minimodel profiler
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD \
  GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
  exl_glm/python GLM/profile_prefill.py -L 4096 --max_chunk 512   # then 16384, 32768
# full model (5-GPU, exact placement): coherence + reference speed bench
CUDA_VISIBLE_DEVICES=0,3,4,2,1 PYTHONPATH=$PWD \
  GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
  GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
  exl_glm/python GLM/bench_step3_decode_vs_ctx.py --lengths 4096,8192,16384,32768 \
  --n_warm 4 --n_meas 16 --max_chunk 512 --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu.yaml
```
- **Models**: minimodel `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6`;
  full `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`.
- **CUDA_VISIBLE_DEVICES=0,3,4,2,1** remaps to log `cuda:[0..4]` = phys 0/3/4/2/1
  (cuda:0,1=RTX PRO 6000 SM120, cuda:2=5090 SM120, cuda:3=4090, cuda:4=3090).
- **Log every run** in `GLM/experiment_result.md` (date, code state, command,
  GPUs/placement, prefill AND decode tok/s, correctness, conclusion).
- **Commit** completed/tested changes (AGENTS.md: active working mode, many
  incremental commits are fine).

---

## ✅ STATUS — b12x fused sparse PREFILL is DONE and validated (2026-06-26)

`forward_cache_latent_b12x_extend` (the prefill analogue of decode
`forward_cache_latent_b12x`) is implemented, gated by `GLM_MLA_B12X_EXTEND=1`
(SM120-only, mirrors the decode gate), and validated all three steps:

1. **Minimodel bit-close** — b12x kernel `pv` vs torch-sparse reference on identical
   inputs: **stable ~1.0–1.7% relative error** across all chunks/contexts (cs=0..3584,
   L=512..4095, k_sel=512..2048, sparse-active included) = pure FP8 re-quant noise,
   no causal/selection bug. Greedy 100% match @ decode=16; non-degenerate.
2. **Minimodel profiler** — `b12x_kernel` per_tok is **FLAT O(N·k)** (14.6→12.8→12.4
   µs/tok @ 4k→16k→32k) vs dense `pf_attn` 48.9→187→388 (O(N²)). Total MLA prefill
   1.14x/3.9x/6.5x at 4k/16k/32k.
3. **Full-model** — coherence PASS (non-degenerate, first tokens identical) +
   reference prefill-speed bench: **1.43x/1.60x/1.98x/2.38x** at 4k/8k/16k/32k
   (dense 357/274/169/94 → sparse-extend 511/438/335/223 tok/s; 32k TTFT 350s→147s).

Key design point (the correctness crux): **the kernel imposes NO causal mask** — it
has no token-position info. Causality lives entirely in the selection: the indexer
masks positions > cs+i to -inf before topk, so `sel[i]` is causal-first, and we pass
a per-token `topk_length = min(k_sel, cs+i+1)` so token i attends to exactly its
causal selections. This matches the torch sparse path (causal mask + DSA mask)
bit-for-bit in which slots are attended.

### ⏭️ NEXT LEVER — the prefill indexer score (`pf_idx`) is now O(N²) and dominates

The fused kernel killed the O(N²) attention, but producing the top-k SELECTION
itself is still O(N²): `_glm_indexer_forward` (cache_only=False at prefill) computes
the full `[s, nH=32, T]` score tensor. On the minimodel profiler `pf_idx` is now
38%→45%→58% at 4k→16k→32k and GROWS with context (per_tok 28→24→36 µs). At 32k
full-model it is the dominant remaining prefill cost (the slope 511→223 across
4k→32k is mostly the indexer). The fix is a **fused/chunked prefill indexer-score
kernel** — the prefill analogue of the decode `GLM_IDX_SCORE_KERNEL`
(`_glm_indexer_score_kernel`, ext.glm_idx_score, scores [0,T) for s==1 in one
launch, CUDA-graphable with no bucketing). A prefill version scores [s,T) → [s,T]
index_scores in one fused kernel (no `[s,nH,T]` materialization), then eager topk
per token (topk is graph-unsafe). That should make prefill cost ~flat with context
(the hundreds-of-k user goal). Watch VRAM at 32k+ on the packed SM120 GPUs.

### Reproduce / extend (env: exl_glm)

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
# minimodel bit-close (single SM120, cuda:0)
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=$PWD GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 exl_glm/python GLM/test_b12x_extend_correctness.py \
  -L 4096 --decode 64 --max_chunk 512
# numerical check (pv vs torch-sparse ref): add GLM_B12X_EXTEND_DEBUG=1
# minimodel prefill profiler: GLM/profile_prefill.py -L 4096/16384/32768 (+GLM_MLA_B12X_EXTEND=1)
# full-model coherence: GLM/test_b12x_extend_correctness_full.py (5-GPU, see header)
# full-model prefill-speed bench: GLM/bench_step3_decode_vs_ctx.py (+GLM_MLA_B12X_EXTEND=1)
```

Files touched: `exllamav3/modules/mla.py` (`forward_cache_latent_b12x_extend`,
`_b12x_extend_wanted` gate, `GLM_B12X_EXTEND_DEBUG` hook),
`GLM/bench_step3_decode_vs_ctx.py` (set_config threads extend),
`GLM/test_b12x_extend_correctness.py` + `..._full.py` (new gates),
`GLM/profile_prefill.py` (reports `b12x_kernel` region).

---

## (Original context below — background + the now-resolved Lever analysis. Lever 0
## DONE, Lever 1 void (no dense extend), Lever 2 gated PASS, START-HERE lever DONE.)

## ⚡ [RESOLVED] START HERE — b12x fused SM120 sparse PREFILL (DONE 2026-06-26)

The b12x fused sparse PREFILL lever below is IMPLEMENTED and VALIDATED (see STATUS
above). The original analysis is kept for reference; the implementation contract
(`run_unified_prefill` is sparse-only, topk∈{512,1024,2048}; the FP8 cache is
already packed every forward; the causal-via-selection crux) was followed.

### What is already proven (do NOT re-litigate)

1. **`pf_attn` (dense O(N²) matmul attention loop) is THE prefill bottleneck.** Profiler
   (`GLM/profile_prefill.py`, minimodel 4-layer, exclusive cuda.Event): its share grows
   58% → 91% → 96% (4k→16k→32k); per-token cost 48.7 → 187 → 387 µs (~8× per 8× context = O(N)).
   At 32k projections/o_proj/V-decompress/indexer are ALL <2%. Profiling regions `pf_idx`,
   `pf_attn`, `pf_vdec`, `pf_oproj` are already wired in `mla.py::forward_cache_latent`.
2. **The model is NATIVELY sparse in BOTH prefill and decode** (GlmMoeDsa; HF applies the
   indexer at prefill too). We were running prefill DENSE only as a workaround for a
   never-debugged "collapse" note.
3. **Sparse prefill (`GLM_DSA_PREFILL_SPARSE=1`) is NON-DEGENERATE on BOTH minimodel AND full
   5-GPU quant** (`GLM/test_sparse_prefill_correctness.py`, `..._full.py`). The historical
   "collapse" note in `mla.py:~1628` is **STALE** — it does not reproduce anywhere.
   → **You may safely delete/rewrite that comment** when you touch this code.
4. **The full indexer scoring at prefill (`cache_only=False`) did NOT OOM** at L=8192 on the
   packed GPUs (the old comment claims it does). 32k still untested — watch VRAM there.
5. **The current torch-masking sparse path gives ZERO speedup** (313 vs 306 tok/s @ 8k full
   model). It still computes the full O(N²) score matrix then masks. The speedup REQUIRES the
   fused kernel. This is the whole point of the task.

### b12x prefill kernel contract (read before coding)

- `b12x/attention/mla/prefill.py::run_unified_prefill(q, kv_cache, topk_indices, sm_scale,
  page_block_size, topk_length, output)` — single-pass fused SM120 sparse MLA prefill.
  Routed via `b12x/attention/mla/api.py::sparse_mla_extend_forward` (mode in
  `("extend","verify","draft_extend")`) → `_run_sm120_prefill` (api.py:635).
- **It is SPARSE-ONLY.** Requires `topk_indices` `(T, topk) int32` flat slot-ids, and the GLM
  MG gate needs **`topk in {512, 1024, 2048}`** (`prefill.py` ~line 200; GLM uses 2048 =
  `index_topk`). There is **NO dense path** — a "dense b12x extend" does not exist for long
  context. (So the original handover's "Lever 1 exact dense extend" is void; it fuses into
  this sparse step.) `_MLA_SINGLE_PASS_TARGET_TOPK = 2048`.
- GLM contract: `q_head_dim=576`, `heads` divisible by 16 (GLM has 64 heads → MG_N_HG=2),
  `kv_cache` uint8 FP8 with the GLM 656-byte per-token record (`_GLM_KV_GMEM_STRIDE`).
- Returns `(O[T, heads, D_V=512] bf16, lse[T, heads] f32 base2)`. **D_V=512 = `kv_lora_rank`**
  (the c_kv latent), NOT the decompressed 256. So after the kernel you still do the runtime
  V-decompress `einsum('hsd,hed->hse', pv, wv_b)` + reshape + `o_proj` — **exactly the same
  tail as `forward_cache_latent_b12x`** (the decode path, mla.py:829-). Copy that tail.

### The wiring (in `exllamav3/modules/mla.py::forward_cache_latent`, seqlen>1 branch)

The pieces ALL already exist for decode; you are adding the prefill analogue:

1. **FP8 cache is already packed every forward.** `_b12x_pack_new` (mla.py:~800) runs for both
   prefill and decode under `if self._b12x_latent_wanted:` (mla.py:~1614), mirroring the new
   latent rows into `self._b12x_cache` (uint8 `[max_tokens,1,656]`). So the FP8 cache is
   already valid at prefill. You do NOT need to add packing.
2. **The indexer already produces the indices you need.** With `GLM_DSA_PREFILL_SPARSE=1`,
   `_glm_dsa_topk(..., cache_only=False)` returns `dsa_topk [s, topk] int32` = `[seqlen, 2048]`
   selected slot-ids (mla.py:~1642, the `pf_idx` region). This is EXACTLY `topk_indices`.
   (During prefill this runs the full `[s,nH,T]` scoring — see caveat 4 about VRAM at 32k.)
3. **Add the prefill call.** Mirror `forward_cache_latent_b12x`: build a new
   `_ensure_b12x_prefill_plan` (the decode plan uses `max_q_rows=1`, `mode="decode"`; prefill
   needs `max_q_rows=seqlen`/`max_chunk`, `mode="extend"`, `max_width=2048`). Call
   `sparse_mla_extend_forward` (or directly `run_unified_prefill`) with
   `q_all = Q.squeeze().reshape(seqlen, H, 576).contiguous().bfloat16()`,
   `kv_cache = self._b12x_cache`, `selected_token_offsets = dsa_topk`,
   `cache_seqlens_int32 = [L]`, `nsa_cache_seqlens_int32 = [L]`, `sm_scale = self.sm_scale`.
   Then run the SAME v_decompress + o_proj tail as decode (`forward_cache_latent_b12x`, the
   `with _region("v_decompress")` / `with _region("o_proj")` blocks).
4. **Gate it:** `GLM_MLA_B12X_EXTEND=1` + SM120-only, exactly like decode's
   `_b12x_latent_capable` (reuse `_sm120(m.device)`; the bench's `set_config` already gates
   `_b12x_latent_wanted` per-device — mirror that). Non-SM120 GPUs (4090/3090 tail layers) fall
   back to the existing dense/sparse torch path (correct everywhere).
5. **Causal mask:** confirm `run_unified_prefill` applies causal masking for prefill (extend
   mode) — it must, but VERIFY against the torch-sparse path on the minimodel. If the kernel
   assumes a pre-built causal selection, the indexer already selects only causal positions.

### Validation order (AGENTS.md discipline — minimodel bit-exact first, then full model)

1. **Minimodel bit-exact vs the torch-sparse path.** Greedy-generate on
   `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6` (single SM120,
   `CUDA_VISIBLE_DEVICES=0`) with `GLM_DSA_PREFILL_SPARSE=1` BOTH with the torch loop (current)
   AND the new b12x kernel (`GLM_MLA_B12X_EXTEND=1`). Compare token IDs — expect near-exact
   (FP8 re-quant is the only diff). Use `GLM/test_sparse_prefill_correctness.py` as the harness
   template. → verify: bit-close greedy tokens; non-degenerate.
2. **Minimodel prefill tok/s** via `GLM/profile_prefill.py` at 4k/16k/32k: `pf_attn` should
   DROP from 96%@32k to a small share and per-token prefill cost should go ~FLAT with context
   (O(N·k), not O(N²)). → verify: pf_attn per_tok_us stops growing ~8× per 8× context.
3. **Full-model coherence + reference bench.** Run
   `GLM/test_sparse_prefill_correctness_full.py` (non-degenerate) then
   `GLM/bench_step3_decode_vs_ctx.py --placement_yaml GLM/glm5_2_placement_5gpu.yaml` with
   `GLM_MLA_B12X_EXTEND=1` (you must thread this env flag through the bench's `set_config`).
   Compare prefill tok/s vs the reference snapshot below (8k dense 274.5 → expect materially
   higher + flatter with context). Record BOTH prefill AND decode. → verify: prefill tok/s up,
   decode unchanged, non-degenerate.

### Known risks / things to watch

- **VRAM at 32k:** full indexer scoring (`cache_only=False`) is `[s=chunk, nH=32, T]`. It was
  fine at 8k; 32k may OOM the packed SM120 GPUs. If it does, the fix is a chunked/fused indexer
  score (Step 3 already has a fused `GLM_IDX_SCORE_KERNEL` for decode s==1 — a prefill analogue
  may be needed), NOT abandoning sparse prefill. Log in `experiment_result.md`.
- **Plan recompiles:** the decode plan pins the index WIDTH constant to avoid per-token
  recompile (mla.py:~680 docstring). Prefill `max_q_rows`/`mode` must likewise be fixed once;
  chunked prefill (max_chunk=512) means `T` grows per chunk — confirm no per-chunk recompile.
- **b12x graph capture:** decode uses `GLM_B12X_DECODE_GRAPH`. Prefill extend capture is a
  later optimization; do eager first, prove correctness + speed, then graph.

### Files you will touch

- `exllamav3/modules/mla.py` — `forward_cache_latent` (add the b12x extend branch ~line 1644),
  new `_ensure_b12x_prefill_plan` + a `forward_cache_latent_b12x_extend` (mirror
  `forward_cache_latent_b12x`), gate `_b12x_extend_wanted` like `_b12x_latent_wanted`.
- `GLM/bench_step3_decode_vs_ctx.py` — thread `GLM_MLA_B12X_EXTEND` through `set_config`.
- `GLM/experiment_result.md` — log every run (AGENTS.md mandatory).

---

## (Original context below — still valid background; the "Strategy" levers are now resolved
## by the START HERE section above: Lever 0 DONE, Lever 1 void (no dense extend), Lever 2 gated PASS.)


## Why this exists — prefill is now THE bottleneck

The reference snapshot (exact-pinned 5-GPU placement, `GLM/glm5_2_placement_5gpu.yaml`) measured
**both prefill and decode** (AGENTS.md now mandates this). Decode got all prior optimization;
prefill did not, and it now dominates long-context usability:

| L | prefill tok/s | decode dense | TTFT |
|------|------|------|------|
| 4096 | 358.8 | 25.36 | 11.4 s |
| 8192 | 274.5 | 24.46 | 29.8 s |
| 16384 | 169.1 | 22.68 | 96.9 s |
| 32768 | **93.6** | 18.51 | **350 s (5.8 min)** |

Prefill collapses with context (359 → 94 tok/s). **User goal: hundreds-of-k context** — at this
rate 100k prefill is ~30+ minutes. This handover is the prefill-optimization bootstrap.

## Where prefill time goes (code-grounded)

Prefill attention is in `exllamav3/modules/mla.py::forward_cache_latent`, the `seqlen > 1` branch
(~line 1586-1680). It is a **plain-torch matmul attention over the 576-wide latent**, run in a
Python sub-chunk loop:

```python
# latent head_dim = 576 (c_kv 512 | k_rope 64). flash_attn caps head_dim at 256, so FA is NOT used.
qsub = int(os.environ.get("GLM_MLA_LATENT_QSUB", "32"))
for qs in range(0, seqlen, qsub):
    scores = torch.matmul(Qh[:, qs:qe, :], lt) * sm_scale   # [H=64, qsub, L]  O(H·s·L)=O(N²), float32
    scores += causal_where(...)
    attn = softmax(scores)
    out_pv[:, qs:qe] = attn @ V                              # [H, qsub, 512]
out_h = einsum("hsd,hed->hse", out_pv, wv_b)                # runtime V-decompress -> [H,s,256]
out = o_proj(...)
```

Three properties make it slow: (1) **O(N²) compute** materialized as `[H,s,L]`; (2) **float32,
Python loop** (no fused kernel — FA can't take head_dim 576); (3) runs on **all 5 GPUs incl. the
slow 4090 tail** (pipeline-parallel prefill latency = SUM over layers, so the 4090's dense O(N²)
at ~1 TB/s dominates the collapse).

Two independent facts to exploit:
- **Prefill is identical dense vs sparse** (~1.00x in the snapshot) because the DSA indexer
  selection is SKIPPED during prefill (`cache_only=True` at line ~1647). So sparsity is a
  completely untapped prefill lever.
- **b12x already has a fused SM120 prefill kernel** that is the prefill analogue of the already-
  wired decode kernel — see "Lever 1".

## Strategy (agreed with user): levers in this order

### Lever 0 — Profile prefill FIRST (cheap, do before any code change)
Don't guess. Confirm the matmul attention is the dominant region vs `lat_proj` / `o_proj` / the
indexer K-cache build. The decode profiler `GLM/profile_step3_sparse_decode.py` is **decode-only**
(it gates the profiler window on `seqlen==1`, skipping all prefill). Write a **prefill** profiler
that times the prefill pass. Infrastructure exists: `_region(name)` in `mla.py` (line 20) records
`cuda.Event` regions under `GLM_PROFILE_REGIONS=1` + `_REGION_RECORDING`. Currently the prefill
path has FEW `_region()` calls (the loop body, `lat_proj`, `o_proj` are not all wrapped) — add
regions around: `lat_proj`, the sub-chunk attention loop (split `scores` matmul vs `softmax` vs
`attn@V`), the `wv_b` V-decompress einsum, `o_proj`. Run on the **minimodel** (single SM120 GPU,
fast iteration): `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6`. Report
per-region us/layer at L=4k/16k/32k.

### Lever 1 — b12x SM120 `extend`/prefill kernel for latent MLA (biggest exact win, do this next)
b12x has `sparse_mla_extend_forward` + `_run_sm120_prefill` → `run_unified_prefill`
(`/mnt/nvme2n1/gallama2/minimaxm3/b12x/b12x/attention/mla/api.py` lines ~390, ~635). This is the
**prefill analogue of `run_unified_decode`** already wired for decode in
`forward_cache_latent_b12x` (mla.py ~829). It is a fused single-pass prefill over the FP8 latent
cache → replaces the Python matmul+softmax+materialized `[H,s,L]` with one fused launch (far less
memory traffic, no Python loop). **Exact (dense) — no correctness risk.** This directly attacks
the 70/78 layers on SM120 (cuda:0/1/2). Gate it like the decode kernel: `GLM_MLA_B12X_EXTEND=1`,
SM120-only (`_b12x_*_capable` checks already exist), fall back to the torch matmul path on the
4090/3090. Validate bit-exactness on the **minimodel** first (the project's discipline), then run
the full-model reference bench (`GLM/bench_step3_decode_vs_ctx.py --placement_yaml
GLM/glm5_2_placement_5gpu.yaml`) and compare prefill tok/s to the snapshot above.
- Sub-question: does `run_unified_prefill` need selected_indices (sparse) or accept dense (all
  keys)? Check `_resolve_mla_prefill_strategy` (api.py ~140) — "single" vs "split" strategy. If it
  is sparse-only, Lever 1 and Lever 2 fuse into one step (fused sparse prefill).

### Lever 2 — Apply DSA sparsity to PREFILL (`GLM_DSA_PREFILL_SPARSE`, the fundamental long-context fix)
The flag exists (~mla.py line 1643, `prefill_sparse = GLM_DSA_PREFILL_SPARSE != "0"`); currently
**OFF** because sparse-prefill on the quantized model degraded cached hidden states past
`index_topk` and collapsed generation (per the code comment + `experiment_result.md`). If applied,
the indexer selects top-2048 keys per chunk → **O(N·2048) instead of O(N²)** → flat prefill cost,
which is the ONLY thing that makes 100k+ context feasible. **This is an approximation (top-k), not
exact** — gated behind a correctness fix. Approach: (a) re-enable on the minimodel, (b) debug why
generation collapses (likely the cached hidden states / RoPE on selected positions / the chunk
boundary), (c) prove non-degenerate greedy generation, (d) only then enable full-model. Do this
AFTER Lever 1 (Lever 1 may make Lever 2 unnecessary below ~32k, and a correct dense baseline makes
the sparse-prefill correctness regression easier to isolate).

### Lever 3 — Placement: keep prefill off the slow 4090/3090
Even with Levers 1-2, pipeline-parallel prefill sums layer latencies; the 4090 tail (layers 70-77,
incl. epilog) runs dense O(N²) at ~1 TB/s. Options: (a) move the dense tail layers back onto the 3
SM120 GPUs (15-17 GB headroom exists; may fit once Lever 1 shrinks prefill scratch — sweep reserve
in `glm5_2_placement_5gpu.yaml`); (b) **MoE-expert offload** — keep ALL attention+prefill on SM120,
offload only the memory-bound MoE experts (8/256 active/token) to 3090/4090 via segmented
non-contiguous placement (`model_segmented.py` supports `ls` segments; needs a placement that
splits a layer's MoE across devices — see `placement_ep3_tp2.yaml` for the MiniMax EP pattern). (b)
is the "efficient mixed setup" the user ultimately wants; it is a larger design effort.

### Lever 4 (enabler, not a speed win) — smaller `max_chunk`
`--max_chunk` (default 512) cuts the per-chunk `[H, chunk, L]` peak so more layers fit on SM120;
it does NOT reduce total O(N²) work (adds overhead). Use only to enable Lever 3 packing.

## Reproduce / baseline commands

Reference bench (compare prefill numbers against the snapshot table above):
```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/bench_step3_decode_vs_ctx.py \
  --lengths 4096,8192,16384,32768 --n_warm 4 --n_meas 16 --max_chunk 512 \
  --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml
```
- **5-GPU exact placement** is pinned by `GLM/glm5_2_placement_5gpu.yaml` (committed). Layer→GPU:
  cuda:0=layers[0,27), cuda:1=[27,60), cuda:2=[60,70), cuda:3/4090=[70,78)+epilog, cuda:4/3090=IDLE.
  All DSA indexer "full" layers (0,1,2,6,...,74) are on SM120 so b12x sparse + glm_idx_score run there.
- **Minimodel** (single SM120, fast iteration + bit-exact correctness target):
  `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6`, `CUDA_VISIBLE_DEVICES=0`.
- `CUDA_VISIBLE_DEVICES=0,3,4,2,1` remaps to log `cuda:[0..4]` = phys 0/3/4/2/1. Do NOT run the b12x
  path on cuda:3/4 (4090/3090, SM<120) — the bench's `set_config` already gates `_b12x_latent_wanted`
  on `_sm120(m.device)` (committed); mirror that gating for any new extend path.

## Rules (from AGENTS.md, mandatory)
- **Always measure BOTH prefill and decode.** Prefill is the wall; a decode-only number hides it.
  The bench already prints both. Don't strip the prefill column.
- **Pin exact placement** (`--placement_yaml`) for any reference number; don't use bare `--reserve`.
- **Minimodel bit-exact first**, then full-model coherence gate + reference bench. The full 3-GPU
  model is non-deterministic run-to-run; the minimodel is the clean correctness target.
- **Ext build:** if a fresh `exl_glm` env is created it JIT-builds `exllamav3_ext` sm_120-only by
  default. Rebuild with `CUDA_HOME=/usr/local/cuda-12.8 TORCH_CUDA_ARCH_LIST="8.6;8.9;12.0"` and all
  GPUs visible, or the 3090/4090 fail with `NO_KERNEL_IMAGE`. (Already done in the current env's
  `~/.cache/torch_extensions/py312_cu132/exllamav3_ext`.)
- Update `GLM/experiment_result.md` after every run (date, code state, command, GPUs/placement,
  cache/max_chunk/n_warm/n_meas, prefill AND decode tok/s + TTFT, correctness, conclusion).

## Suggested first session (Lever 0 → Lever 1)
1. Write `GLM/profile_prefill.py` (mirror `profile_step3_sparse_decode.py` but time the `seqlen>1`
   pass; add `_region()` calls around the prefill loop body / projections in `mla.py`). Run on the
   minimodel at 4k/16k/32k → rank regions. → verify: a per-region us/layer breakdown.
2. Inspect `run_unified_prefill` / `_resolve_mla_prefill_strategy` in b12x (`api.py` ~140,~635) to
   confirm the dense-vs-sparse contract. → verify: does it accept dense (all-keys) extend, or only
   sparse top-k?
3. Wire `GLM_MLA_B12X_EXTEND` in `forward_cache_latent` (`seqlen>1`): call `run_unified_prefill`
   instead of the torch matmul loop, SM120-gated, minimodel bit-exact check. → verify: bit-identical
   greedy tokens vs current path on the minimodel; then full-model prefill tok/s vs snapshot.
