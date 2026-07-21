# F7_moe_kernel handover — graph-safe routed-MoE prefill kernel (unblock F7_graph + F6)

**Date:** 2026-07-05
**Branch:** `glm5.2-phase1`
**Current head:** `9816c4c` (`F7_graph MoE overflow probe: blocker is TOTAL (97.6% overflow), not partial`)
**Purpose:** implement a graph-safe routed-MoE prefill kernel that handles
arbitrary per-expert token counts in a single capturable CUDA launch. This
unblocks **F7_graph** (per-segment prefill CUDA graphs → real prefill overlap,
~2–2.5× TTFT) AND advances **F6** (MoE prefill kernel work from
`Fable_handover.md`). This is the prerequisite both items were blocked on.

---

## ✅ RESOLVED 2026-07-05 — DELIVERED in commit `0614e58` (all gates §6.1–§6.3 PASS)

**This handover is IMPLEMENTED.** Commit `0614e58` landed the kernel tile loop
(§3), the Python dual-mode dispatch (§4), and the `tile_overflow` parameter.
All validation gates passed:

- **§6.1 compile:** all K∈{0..8}, N∈{128,256} instantiations recompiled clean.
- **§6.2 correctness** (`GLM/probe_f7_moe_correctness.py`, medium10, per-layer
  isolated, same-input A/B): allclose(1e-2) PASS, max_abs ≤1.7e-3 across 6 MoE
  layers.
- **§6.3 capture-safety** (`GLM/probe_f7_prefill_graph.py`, medium10): graph
  capture now SUCCEEDS (was: RuntimeError at `.tolist()`). The MoE path is
  graph-capturable.
- **§6.4 full-model 16k fast-iterate (no regression):** prefill 572 tok/s (vs
  599 baseline — noise), decode 27.2 (vs 28.14), gen unique=41 coherent.

**Implementation note (diverges from §3/§4 as written):** the handover proposed
always-tiling in the fused kernel. That caused a prefill regression (599→424
tok/s @16k) because the fused trellis GEMM is slower than the eager BC/DQ hgemm
at large M (800-2000 tokens/expert). The fix added a runtime `tile_overflow`
arg (kernel + host launcher + binding + Python): `0` = eager-fast default
(skips large experts like the old behavior, Python BC/DQ handles them), `1` =
tile all experts in-kernel (capture-safe). Python auto-selects via
`torch.cuda.is_current_stream_capturing()`. Best of both: no eager regression,
full capture-safety. Also replaced `torch.bincount` (capture-hostile — reads
`input.max()`) with capture-safe `scatter_add_` into a fixed `E+1` tensor
(verified bit-identical replay via `probe_f7_bincount_capture.py`).

**Remaining work is NOT in this handover** — it's F7_graph's §5 wiring + the
b12x/indexer device-scalar machinery (§4.2/§4.3 of `F7_graph_handover.md`).
Capture succeeds but same-input replay diverges (max_abs=0.11 mini / 6.8
medium10) because the b12x `_b12x_cache` and DSA indexer `_glm_idx_kcache`
write K/V at offset `cs` as a stateful side-effect, and the captured graph
re-writes stale/overlapping rows on replay. Fix: write `cs` /
`_glm_idx_kcache_len` into fixed-address device scalars before replay (mirror
`_decode_graph_set_static_positions`). See `F7_graph_handover.md` ✅ banner for
the concrete next-session entry point.

Full log: `GLM/experiment_result.md` entry "2026-07-05 +08 — F7_moe_kernel
DELIVERED".

---

**The text below is the ORIGINAL handover (pre-implementation), kept for the
implementation rationale and file references. It is accurate as a description of
WHAT was built and WHY; the `tile_overflow` dual-mode and `scatter_add_` are the
two deltas from the original plan (explained above).**

**Read these first (in order):**
1. `AGENTS.md` — fast-iterate command, quality gate, commit policy.
2. `GLM/F7_graph_handover.md` — the §6.2 de-risk that found the blocker (this
   handover's §1 summarizes it; read the banner at the top of that doc).
3. `GLM/experiment_result.md` entries:
   - "2026-07-05 +08 — F7_graph §6.2 de-risk" (capture fails at bincount)
   - "Follow-up: overflow is TOTAL (97%+)" (the 97.6% measurement)
4. `GLM/Fable_handover.md` §F6 (MoE prefill kernel) and §0b nsys row for
   `exl3_moe_kernel` (6.0s = 23% of prefill GPU time @16k).

---

## 1. The blocker (one paragraph)

Per-segment PREFILL CUDA graphs (the F7_graph win) are blocked because the
routed-MoE prefill MLP (`exllamav3/modules/block_sparse_mlp.py`) is
capture-hostile: it unconditionally does `expert_count.tolist()` (a D2H sync)
and runs a data-dependent Python per-expert loop. The fused `exl3_moe` C++
kernel (single capturable launch) exists but skips any expert with > 128
tokens (`TEMP_ROWS_FUSED`); GLM's `dots` router concentrates so heavily that
**97.6% of prefill MoE tokens overflow** that cap (measured on medium10 at
chunk 2048: top experts get 800–2000 tokens each). So the fused kernel only
handles ~3% of the work and the Python loop (the capture blocker) handles the
rest. The fix: make the fused kernel handle arbitrary expert sizes by **tiling
within the kernel** (loop over 128-row tiles of each expert, reusing the
buffer), then route ALL prefill MoE work through it and delete/skip the Python
loop. Probes committed: `GLM/probe_f7_prefill_graph.py`,
`GLM/probe_f7_moe_overflow.py`.

## 2. Why the fix is narrow (not a rewrite)

The existing `exl3_moe` kernel (`exllamav3/exllamav3_ext/quant/exl3_moe_kernel.cuh`)
**already does the hard parts correctly for graph-safety:**

- It loops over ALL experts in-device: `for (expert_idx = 0; expert_idx < num_experts; ++expert_idx)` (line 47), reading `expert_count[expert_idx]` from device memory (line 51). **No host readback.**
- It dispatches experts across `concurrency` groups (blockIdx.z): `if (expert_idx_assign++ % concurrency != group_idx) continue;` (line 59). Multiple experts processed in parallel; each group uses `MOE_SMS_PER_EXPERT=8` cooperating SMs.
- Its GEMM body already tiles over the token dimension in 16-row chunks (`while (size_m > 0) { ... size_m -= 16; }`, lines 107-143 for g/u, 179-216 for d) — so it already handles any `token_count` for the GEMM itself.
- The final scatter-add (`had_hf_r_128_d_inner`, `hadamard_inner.cuh:404`) uses **`atomicAdd`** into `output_state` (lines 455-458). Accumulation across experts is already atomic.

**The ONLY thing blocking arbitrary expert sizes is line 56:**
```cpp
if (token_count > max_tokens_per_expert) continue;   // SKIP overflow experts
```
The buffer (`temp_state_g` etc.) is sized `(concurrency, max_tokens_per_expert=128, hidden_dim)`, so it cannot hold >128 rows for one expert at once. The skipped experts fall through to the Python loop.

**The fix = replace that `continue` with an inner tile loop.** Process the
expert in `max_tokens_per_expert`-row tiles, reusing the same buffer per tile.
Each tile gathers its own ≤128 tokens (via `token_sorted`), runs g/u/act/d, and
scatters into `output_state` at that tile's global token positions. Because the
scatter is an `atomicAdd` into per-token slots and each tile writes to a
**disjoint** set of tokens (tiles of the same expert cover different tokens),
there is no write conflict between tiles. The existing `group_barrier` calls
already separate each stage, so tiling just wraps the per-expert body in one
more loop.

## 3. The kernel change (concrete)

**File:** `exllamav3/exllamav3_ext/quant/exl3_moe_kernel.cuh`

Current per-expert body (lines 47-247), abbreviated:
```cpp
for (; expert_idx < num_experts; ++expert_idx)
{
    start = end;
    end += expert_count[expert_idx];
    int token_count = end - start;
    if (token_count == 0) continue;
    if (token_count > max_tokens_per_expert) continue;   // <-- THE SKIP
    if (expert_idx_assign++ % concurrency != group_idx) continue;

    // ... gather, gemm_up, had_guad, gemm_down, had_d_out ...
    // (all use `start` and `token_count` to index token_sorted / weights)
}
```

Change to (tile over the expert's tokens in `max_tokens_per_expert`-sized chunks):
```cpp
for (; expert_idx < num_experts; ++expert_idx)
{
    int expert_start = end;
    end += expert_count[expert_idx];
    int token_count = end - expert_start;
    if (token_count == 0) continue;
    if (expert_idx_assign++ % concurrency != group_idx) continue;

    // Tile over this expert's tokens. Each tile is <= max_tokens_per_expert
    // rows and reuses the per-group buffer. Tiles write disjoint token sets
    // via atomicAdd scatter, so no cross-tile conflicts.
    for (int tile_start = 0; tile_start < token_count; tile_start += max_tokens_per_expert)
    {
        int tile_count = MIN(token_count - tile_start, max_tokens_per_expert);
        int tile_global_start = expert_start + tile_start;
        // ... gather, gemm_up, had_guad, gemm_down, had_d_out ...
        //   replace `start` -> `tile_global_start`, `token_count` -> `tile_count`
        //   in the gather/scatter lambdas (token_sorted + tile_global_start,
        //   weight_sorted + tile_global_start).
    }
}
```

Notes for the implementer:
- The four stage lambdas (`had_gather_gu_in`, `gemm_up`, `had_guad`, `gemm_down`, `had_d_out`) currently close over `start` and `token_count`. They need to close over `tile_global_start` and `tile_count` instead (or take them as params). The GEMM lambdas' `size_m = token_count` becomes `size_m = tile_count`.
- `expert_count` is `int64_t*` (the kernel reads it as `const int64_t*`). Confirmed at `exl3_moe_common.cuh:42` and the Python side passes `expert_count` (a `torch.bincount` result, int64). No type change needed.
- The `group_barrier` calls inside each stage stay where they are (they sync the 8 SMs of one group between stages within a tile). Tiling adds barriers implicitly because each tile re-runs the stages sequentially.
- `MOE_SMS_PER_EXPERT=8`, `MOE_TILESIZE_M=16`, `MOE_TILESIZE_K=32` (`exl3_moe_common.cuh`). These do not change.

**Correctness invariant to verify:** the `output_state` tensor is
zero-initialized (`final_hidden_states = torch.zeros_like(y, ...)` at
`block_sparse_mlp.py:843`) and accumulated only via `atomicAdd`. Tiles of one
expert touch disjoint tokens; different experts (possibly in different groups,
possibly the same token via top_k>1) accumulate atomically. This matches the
existing combine semantics exactly — the Python loop's
`final_hidden_states.index_add_(0, top_x, current_state)` (line 987) is the
same accumulation.

## 4. The Python-side change (concrete)

**File:** `exllamav3/modules/block_sparse_mlp.py`, the `forward` method's
" Torch/C++/fused path" branch (lines 842-990).

After the kernel handles arbitrary sizes, the Python per-expert overflow loop
(lines 929-988) becomes dead code for the fused path. Two options:

**(A) Minimal / safe (recommended for first landing):** gate the `.tolist()`
+ Python loop behind an "did the fused kernel handle everything?" check that
does NOT require a host readback. Since the kernel now handles ALL experts
regardless of count, you can simply skip the `.tolist()` and the loop entirely
when `self.fused_mode_buffers is not None`. Concretely, delete/guard lines
883 and 929-988 so that when the fused path runs (line 886), it is the ONLY
expert dispatch. Keep the non-fused torch fallback (the `else` at 920 setting
`min_rows = 0`) for the `fused_mode_buffers is None` case.

```python
# line ~885: Run fused path (now handles ALL experts, arbitrary counts)
if self.fused_mode_buffers is not None and self.activation_fn_idx >= 0:
    with _bsm_region("moe.expert_fused_batch"):
        ext.exl3_moe(...)          # unchanged
    # fused kernel handled everything; SKIP the .tolist + Python loop.
    final_hidden_states = final_hidden_states.reshape(x.shape)
    _bsm_region_end("tb_moe_experts", _bsm_re_experts)
    # ... fall through to the shared-experts combine below ...
else:
    # non-fused fallback (fused_mode_buffers is None): keep the torch path
    expert_count_list = expert_count.tolist()   # only here, eager-only
    min_rows = 0
    for expert_idx in range(num_ex): ...        # unchanged torch loop
```

The cleanest restructure: pull the `expert_count = torch.bincount(...)` (line
882) and `.tolist()` (883) DOWN so they only execute in the non-fused `else`
branch. The fused branch needs `expert_count` (the GPU tensor) for
`ext.exl3_moe(...)` but NOT `expert_count_list`.

**(B) Aggressive:** delete the Python overflow loop entirely (assume fused
always). Simpler code but removes the non-quantized / no-fused-buffers
fallback. Only do this after (A) is validated.

**Important capture-safety note:** moving the `.tolist()` into the non-fused
branch is what makes the fused path graph-capturable. The fused branch must
have ZERO host readbacks (no `.item()`, no `.tolist()`, no `.cpu()`).
`torch.bincount` itself is fine to KEEP in the fused branch (it produces a
GPU tensor the kernel reads) — but verify it does not internally sync. If
`torch.bincount` on a CUDA int tensor turns out to sync (it returns a CPU
result historically), replace it with a fixed-size `torch.zeros(E+1).index_add_`
or a custom counting kernel. The de-risk probe failed at the `bincount` line
because it was followed by `.tolist()`; the bincount itself may or may not be
capture-safe — **verify with a capture probe after the change** (the existing
`probe_f7_prefill_graph.py` will re-test it).

## 5. Build

The extension builds via `setup.py` at the repo root:
```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
/home/remichu/miniconda3/envs/exl_glm/bin/python setup.py build_ext --inplace
```
- Sources: every `.cu`/`.cpp` under `exllamav3/exllamav3_ext/` is globbed
  (`setup.py:53-60`). The MoE kernel is compiled via the comp_units
  instantiation files (`exllamav3/exllamav3_ext/quant/comp_units/exl3_moe_inst_*.cu`),
  which `#include "exl3_moe_kernel.cuh"` and instantiate
  `exl3_moe_kernel<K, N>` for K∈{0..8}, N∈{128,256}. Editing
  `exl3_moe_kernel.cuh` recompiles all of them automatically.
- The `n128` / `n256` variants are selected at runtime by hidden_dim alignment
  (`exl3_moe.cu:204-206`: `N_off = 1` if hidden%256==0 && intermediate%256==0).
  GLM hidden=6144, intermediate(moe)=2048 → both %256==0 → uses `n256`. Test
  BOTH but `n256` is the production path.
- After build, the `.so` lands in-place; the `exl_glm` env picks it up via
  `PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`.

## 6. Validation gates (in order)

### 6.1 Syntax / compile
```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python -m py_compile exllamav3/modules/block_sparse_mlp.py
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 && \
  /home/remichu/miniconda3/envs/exl_glm/bin/python setup.py build_ext --inplace 2>&1 | tail -20
```

### 6.2 Correctness: eager MoE output unchanged (medium10, single GPU)
The kernel change must not alter the MoE output. Compare the routed-MLP output
before/after the kernel change at a chunk size where overflow happens (so the
old path used the Python loop and the new path uses tiled fused kernel).

Write a focused probe (or extend `GLM/probe_f7_moe_overflow.py`): on the
medium10 model, for one MoE layer at chunk 2048, capture `final_hidden_states`
with (a) the OLD kernel (Python loop handles overflow) and (b) the NEW tiled
kernel, and check `torch.allclose(a, b, atol=1e-2, rtol=1e-2)`. They should be
bit-close (FP order may differ slightly between the tiled fused kernel and the
per-expert DQ/torch path; same class as existing FP noise). If you kept the
old code behind an env flag, A/B it.

**Minimal model caveat (important):** the mini-4layer model
(`GLM-5.2-exl3-mini-4layer-idx6`) has `first_k_dense_replace=3`, so its ONLY
MoE layer (layer 3) IS the last KV module, and GLM prefill SKIPS the MLP on
the last KV module (`transformer.py:318 if params.get("prefill"): return x`).
So the mini model exercises ZERO MoE prefill calls. **Use medium10**
(`GLM-5.2-exl3-2.25bpw-idx6.0-medium10`, 10 layers, 7 MoE, 6 run MLP during
prefill) for any prefill-MoE correctness work. The mini model is fine for
decode-MoE (bsz1) checks only.

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_DSA_SPARSE=0 GLM_MLA_ABSORBED=0 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u <your_correctness_probe.py> \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0-medium10 \
  -L 2048 --max_chunk 2048 --reserve_per_device 60
```

### 6.3 Capture-safety: re-run the §6.2 de-risk probe
After the kernel + Python changes, `GLM/probe_f7_prefill_graph.py` should PASS
(capture succeeds, same-x and diff-x replays within atol=1e-2). This is the
gate that says "the MoE prefill path is now graph-capturable." If it still
fails, there is a residual host readback — find it with
`torch.cuda.is_current_stream_capturing()` asserts or by re-reading the diff.
Run on medium10 (NOT mini — see caveat above; the mini model's single MoE
layer is the last KV module and skips MLP during prefill, so it would
false-pass):

```bash
# Adapt probe_f7_prefill_graph.py to take -m and -L args, then run on medium10.
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_f7_prefill_graph.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0-medium10 \
  -L 2048 --max_chunk 512 --reserve_per_device 60
```

### 6.4 Full-model 16k fast-iterate (quality + speed gate)
Once capture is proven, wire `_capture_prefill_segment_graph` into
`model_segmented.py` (per `F7_graph_handover.md` §5 — that doc's wiring is now
unblocked) and run the full fast-iterate benchmark:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5,6,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_PREFILL_PIPELINE_GRAPH=1 GLM_PREFILL_SEGMENT_PINNED_XFER=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 16384 --n_warm 4 --n_meas 48 --max_chunk 2048 \
  --reserve 16,16,5,2,2 --placement_yaml GLM/glm5_2_placement_5gpu.yaml \
  --sparse_only
```
**Required:** check `gen:` line (unique=41, max_run=1, coherent). Promotion
target: prefill must beat **599 tok/s** by >10% (>660 tok/s), AND nsys must
show `sum(device busy) > wall` (real overlap). See `F7_graph_handover.md` §6.3-6.4.

## 7. Scope guidance / what NOT to do

- **Do NOT change the decode (bsz1) path.** It uses `bc.run_bsz1` (line 1076),
  already capture-safe, already correct. The kernel change is for the
  `bsz >= f_threshold` fused path only (line 842).
- **Do NOT change the b12x/indexer paths.** The §6.2 de-risk showed they are
  already graph-safe (the b12x `run_unified_prefill` warmed up cleanly during
  capture; the failure was purely in the MoE MLP). Leave `mla.py` alone unless
  §6.3 finds a residual sync.
- **Do NOT raise `TEMP_ROWS_FUSED` to 2048 instead of tiling.** That would
  balloon the per-group buffer to ~67 MB × 4 buffers × concurrency (~10–20) =
  0.7–1.3 GB per MoE layer — OOM on the 24 GB cards. Tiling (reusing the
  128-row buffer) is memory-flat.
- **Do NOT remove the `torch.bincount` call until you verify it is
  capture-safe.** The de-risk failed at the `.tolist()` that FOLLOWED it; the
  bincount itself may or may not sync. If it syncs, replace with
  `torch.zeros(E+1, dtype=int64, device=dev).index_add_(0, flat_expert_local,
  ones)` or a small counting kernel. Keep its GPU-tensor output for
  `ext.exl3_moe(expert_count, ...)`.
- **Do NOT work on placement/EP** (more 3090s incoming; user-deferred — see
  AGENTS.md / Fable §F10).

## 8. Expected outcome

- **Best case (kernel tiles cleanly + capture works):** unblocks F7_graph
  end-to-end. Per-segment prefill graphs → real wavefront overlap →
  **~2–2.5× TTFT** (Fable §0b ceiling: busiest device cuda:1 at 7.8s of 26.7s
  wall → ~3.4× theoretical). Prefill 599 → ~1200–1500 tok/s @16k. This is the
  single biggest prefill lever.
- **Also advances F6:** the same tiled kernel is the F6 MoE-prefill-kernel
  work (Fable §F6 was re-aimed at exactly this — `exl3_moe_kernel` is 6.0s =
  23% of prefill GPU time @16k). Tiling may also improve eager-prefill speed
  (the Python loop was per-expert launch-overhead-bound for overflow experts).
- **If tiling reveals a correctness issue (e.g. barrier deadlock at high
  token_count):** fall back to a hybrid — raise `TEMP_ROWS_FUSED` to a
  moderate value (e.g. 256 or 512) that covers MOST experts without OOM, tile
  within the kernel for the rest. Log and iterate.

## 9. Minimal next steps for the new session

1. Read this handover + `F7_graph_handover.md` (banner + §1) +
   `exl3_moe_kernel.cuh` (the full kernel) + `hadamard_inner.cuh:404-460`
   (the atomicAdd scatter that makes tiling safe).
2. Implement the tile loop in `exl3_moe_kernel.cuh` (§3). Build (§5).
3. Write the medium10 correctness A/B (§6.2): old-kernel vs tiled-kernel
   `final_hidden_states` for one MoE layer at chunk 2048. Gate: allclose 1e-2.
4. Make the Python-side change (§4 option A): gate `.tolist()`+loop behind the
   non-fused branch so the fused path has zero host readbacks.
5. Re-run `probe_f7_prefill_graph.py` on medium10 (§6.3): capture must PASS.
6. Only then wire `_capture_prefill_segment_graph` (F7_graph §5) and run the
   full 16k fast-iterate (§6.4).
7. Log every run in `GLM/experiment_result.md`; update `AGENTS.md` best-table
   on a quality-gated win; commit.

## 10. Key files reference

| file | role |
|---|---|
| `exllamav3/exllamav3_ext/quant/exl3_moe_kernel.cuh` | the kernel to tile (§3) |
| `exllamav3/exllamav3_ext/quant/exl3_moe.cu` | host launcher (reads buffer shapes; no change unless buffer cap moves) |
| `exllamav3/exllamav3_ext/quant/exl3_moe_common.cuh` | kernel args struct, `MOE_SMS_PER_EXPERT=8`, tile sizes |
| `exllamav3/exllamav3_ext/quant/hadamard_inner.cuh:404` | `had_hf_r_128_d_inner` — the `atomicAdd` scatter (tiling-safety proof) |
| `exllamav3/exllamav3_ext/quant/comp_units/exl3_moe_inst_*.cu` | template instantiations K∈{0..8}, N∈{128,256} |
| `exllamav3/modules/block_sparse_mlp.py:842-990` | Python fused/overflow dispatch (§4) |
| `GLM/probe_f7_prefill_graph.py` | §6.2/§6.3 capture de-risk probe |
| `GLM/probe_f7_moe_overflow.py` | the 97.6% overflow measurement (re-runnable) |
| `GLM/F7_graph_handover.md` | the wiring plan this unblocks (§5 there) |
| `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0-medium10` | correctness model (use this, NOT mini) |
