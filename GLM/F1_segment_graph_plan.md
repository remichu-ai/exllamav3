# F1 Implementation Plan — Per-segment CUDA-graph decode (resolve Blocker 2)

**Date:** 2026-07-03
**Branch:** `glm5.2-phase1`
**Origin:** `GLM/Fable_handover.md` item F1.
**Related:** `GLM/HANDOVER_decode_graph_sizing.md` (sizing/evidence), commit `86d0bab`
("D5 Step 2: per-segment graph prototype + two blockers identified").

---

## 0. Current state (already done — do NOT redo)

F1 is **partially implemented**. The infrastructure exists:

- `_forward_ls_graphed` / `_forward_ls_graph_core` in
  `exllamav3/model/model_ls.py:370-491` — captures the transformer-layer loop
  per segment. Gated by `GLM_DECODE_SEGMENT_GRAPH` (default OFF).
- MLA attention bucketing in `exllamav3/modules/mla.py:1499-1536,2557-2565,2644-2651`
  — pads the latent read to fixed width W, masks stale rows `[T:W]` to -inf.
  Gated by `GLM_MLA_DECODE_GRAPH` (default OFF).
- `GLM/probe_decode_segment_graph.py` — mini-model A/B harness (correctness +
  speed). Already sets both flags.
- **Blocker 1** (EXL3 BC_*MLP internal graph conflict calling
  `cudaDeviceSynchronize` during capture) is **already solved** via
  `params["disable_gated_mlp_bc"]=True` + `os.environ["EXL_BSM_DISABLE_BC"]="1"`
  at `model_ls.py:454-455`. Capture succeeds with this workaround.

## 1. The unsolved blocker (Blocker 2): latent cache write is position-dependent

`_latent_write_read_contig` (`mla.py:1593`) writes the new latent row at:

```python
self._latent_contig_cache[cs:L].copy_(latent_new)   # mla.py:1593
```

where `cs` (= the cache sequence length) **changes every decode token**. The
graph captures the write with the capture-time `cs` baked into the slice; on
replay the write goes to the wrong row, corrupting the cache. Commit `86d0bab`
verified: diverge at token 0, wrong output. The bucketed attention math alone
(without graph capture) is bit-identical, confirming the bucketing is correct —
only the write is broken.

### A second latent bug in the current code

`_decode_graph_latent` (`mla.py:1527`) calls `_decode_graph_set_T(L)` which does
`self._decode_graph_T.fill_(L)` — but `_decode_graph_latent` runs **inside the
captured region** (it's called from `forward_cache_latent`, which is inside
`_run_layers`, which is what the segment graph captures). So the `fill_` is
captured with the capture-time `L` value and will not update on replay. The
`[T:W]` mask would use a stale T. This must be fixed too: the `fill_` must run
**before graph replay** (eager), writing into the fixed-address `_decode_graph_T`
device tensor so the graph reads the fresh T on replay.

This is the same proven pattern as the indexer graph (`_idx_static_pos`,
`mla.py:1783,1810,1844`) and the b12x graph (`sa.copy_(active)` at
`mla.py:1052`): write per-token-varying scalars into a fixed-address device
tensor **before** `graph.replay()`.

---

## 2. The fix

### Core idea: make the cache write graph-safe via `index_copy_`

The only non-graph-safe op is the `cache[cs:L].copy_(latent_new)` slice — Python
slicing with a Python-int `cs` bakes the offset into the captured kernel. The
fix: replace the slice with `index_copy_(0, idx_tensor, latent_new)` where
`idx_tensor` is a **fixed-address** `[1]` int64 device tensor whose *value* (not
address) is set eagerly before each replay.

`index_copy_` is a single in-place op whose write target is determined by the
**value** of the index tensor at replay time — same class as the b12x `active`
scalar and the score-kernel `tdev` pointer, both already proven graph-safe in
this codebase. The write strides are fixed (1 row x 576 half), only the
destination row index varies.

### Change 1 — `mla.py`: graph-safe latent cache write

In `_latent_write_read_contig` (`mla.py:1566`), add a graph-aware write branch:

- New fixed-address buffer on MLA (alongside `_decode_graph_T`, initialized in
  the same place, `mla.py:~353` and `~693`):
  - `self._latent_graph_idx` — `[1]` int64 device tensor (the destination row).

- When the decode graph is active (seqlen==1, `_decode_graph_enabled()`,
  contig cache): write via
  `self._latent_contig_cache.index_copy_(0, self._latent_graph_idx, latent_new)`
  instead of the `[cs:L]` slice. The index tensor's value is filled eagerly
  (see Change 3). During graph capture/warmup the value is whatever `cs` was at
  capture — harmless, because the eager pre-step rewrites it every token before
  replay.

- Keep the return value `self._latent_contig_cache[:L]` → for the graphed path
  return `self._latent_contig_cache[:W]` (the padded bucket view, fixed shape,
  address-stable), exactly as `_decode_graph_latent` already does.

### Change 2 — `mla.py`: move `_decode_graph_set_T` (and the new cs fill) to eager

- `_decode_graph_latent` (`mla.py:1527`) currently calls `_decode_graph_set_T(L)`
  **inside** the captured region. Remove that call from inside the captured
  `forward_cache_latent` path; instead, `_decode_graph_T.fill_(T)` must run in
  the **eager pre-replay step** of `_forward_ls_graph_core` (Change 3), before
  `gs["graph"].replay()`.

- The graphed `forward_cache_latent` still computes `cs` via
  `_cache_seqlen_host(params)` (a host read, no sync) for the read-side bucket
  width `W` and the mask, but it must NOT call `fill_` on the static scalars
  during the captured pass. Add a guard so the fills only run when NOT inside
  graph capture (check `torch.cuda.is_current_stream_capturing()`).

### Change 3 — `model_ls.py`: eager pre-replay sets T + cs on every MLA in the segment

In `_forward_ls_graph_core` (`model_ls.py:433`), add an eager pre-replay step
that, for each MLA module in the segment's `tb_slice`, writes the current `T`
and `cs` into that module's fixed-address device tensors before replay:

```python
# Eager pre-replay: set per-token-varying scalars on each MLA module so the
# graph reads fresh values on replay (graph cannot capture the fill_ itself
# correctly because the fill_ runs inside the captured forward).
cs = _cache_seqlen_host(params)   # sync-free host read
T = cs + 1                        # seqlen==1 decode
from ..modules.mla import MLA
for mod, _inst, _idx in tb_slice:
    attn = getattr(mod, "attn", None)
    if isinstance(attn, MLA) and attn._decode_graph_enabled():
        attn._decode_graph_set_T(T)
        attn._latent_graph_idx.fill_(cs)
static_x = gs["static_x"]
static_x.copy_(x)
gs["graph"].replay()
```

This mirrors exactly what `_b12x_decode_graphed` does (`sa.copy_(active)` before
`self._b12x_graph.replay()` at `mla.py:1052,1083`).

### Change 4 — verify bucket rollover

When `_latent_contig_cache` reallocates (fresh sequence / capacity grow), all
captured segment graphs that reference the old buffer address are stale. The
indexer handles this by clearing `_idx_tail_graphs` on realloc
(`mla.py:1764-1767`). The segment graph lives on the *model* (not the MLA), keyed
by `_ls_graph_{dev.index}` (`model_ls.py:438`). Add a similar invalidation: when
any MLA's `_latent_contig_cache` reallocates, clear the model's `_ls_graph_*`
attributes so the next decode token re-captures against the new buffer address.

(Mini-model detail: the contig cache is grown once at `cs==0` and then stable
for the whole sequence, so within a single generation the address doesn't move.
Cross-sequence / cache-reset is the only realloc trigger — handle it with the
clear-on-realloc guard. The probe already calls `_clear_graph_state` between
runs.)

---

## 3. Implementation steps

### Step 0 — Verify `index_copy_` is CUDA-graph-safe (gate)
Standalone ~10-line test: capture a graph containing
`cache.index_copy_(0, idx, src)`, then `idx.fill_(new_row)` and `g.replay()`;
assert the write landed at `new_row`, not the capture-time row. **This is the
go/no-go gate for the whole approach.** If it fails, fall back to splitting MLA's
forward (much higher complexity — would replan).

### Step 1 — Implement Changes 1-4 above (`mla.py` + `model_ls.py`)
- Add `_latent_graph_idx` buffer to MLA init.
- Graph-safe write in `_latent_write_read_contig`.
- Move `_decode_graph_set_T` + cs fill to the eager pre-replay in
  `_forward_ls_graph_core`, guarded against running inside capture.
- Realloc invalidation of `_ls_graph_*`.

### Step 2 — Mini-model correctness + speed gate (`probe_decode_segment_graph.py`)
Run on the mini model, single GPU (RTX PRO 6000, `CUDA_VISIBLE_DEVICES=0` — GPU 2
is occupied by the quant agent and must be avoided for now):
- **Correctness gate**: bit-identical greedy token IDs vs eager. Both the
  fixed-bucket test (4096 ctx) AND the bucket-crossing test (1024 ctx, 32 decode)
  must PASS. A speed win with wrong output does not count (AGENTS.md rule).
- **Speed**: measure decode tok/s graphed vs eager. Commit `86d0bab` saw 1.12x
  with the write bug (wrong output). With the fix, expect the real win
  (~1.3-1.7x on the mini model per the sizing doc §5).

### Step 3 — Full-model fast-iterate benchmark (16k)
**Only if the mini-model gate passes.** Check GPU 2 is free first (quant agent);
the 16k run needs all 5 GPUs briefly (~2 min). If GPU 2 is still busy, defer this
to when it frees up and report mini-model results only.

Run the AGENTS.md fast-iterate command at 16k with
`GLM_DECODE_SEGMENT_GRAPH=1 GLM_MLA_DECODE_GRAPH=1` added. Compare decode tok/s
vs **23.05** (hybrid, the practical target) / **27.37** (dense-only isolation).
Check `gen:` line for coherence (unique/max_run). Log to
`GLM/experiment_result.md` (mandatory).

### Step 4 — Commit + update tracking
Commit the working code. Update `GLM/experiment_result.md` with the full entry
(date, command, env flags, placement, prefill AND decode, gen quality,
conclusion). If it's a quality-gated win, update the AGENTS.md best-tables.

---

## 4. Scope / path selection (IMPORTANT)

F1 targets the **dense BF16 latent decode path** — the path where dispatch
overhead dominates (CPU ~69% of wall on the mini model, GPU idle ~55%). This is:
- `GLM_MLA_MODE=latent`, b12x OFF for decode, DSA sparse OFF (or gather not yet
  triggered below 32k).
- The 29.74 tok/s @8k dense-only path, and the 23.05 @16k hybrid path (dense
  decode below `GLM_DSA_GATHER_MIN_CTX=32768`).

The sparse gather decode path (>=32k) is **GPU-compute-bound, not dispatch-bound**
(per the 2026-07-03 sparse dispatch profile in `experiment_result.md`:
Self CPU is 0.57x Self CUDA). Segment graphs help it much less — F1 is NOT the
right lever there (that's F4 territory). So validation focuses on <=16k dense.

The segment graph must coexist with the already-graphed b12x/indexer paths
(those are separate CUDAGraphs inside MLA; the segment graph wraps the outer
layer loop). For the dense decode target, b12x/idx are OFF, so no nesting
conflict.

---

## 5. GPU constraint

GPU 2 (RTX 4090) is at 100% utilization — occupied by a running quantization
agent. Plan around it:
- **Mini-model work (Steps 0-2)**: single GPU, use `CUDA_VISIBLE_DEVICES=0`
  (RTX PRO 6000 Blackwell, 97 GB — the mini 4-layer model fits trivially).
- **Full-model 16k (Step 3)**: needs all 5 GPUs. Check `nvidia-smi` before
  launching; if GPU 2 is still busy, defer and report mini-model results only.

---

## 6. Risk & rollback

- Both flags default OFF → zero risk to existing production paths.
- Step 0 (`index_copy_` graph-safety) is the hard gate. If it fails, the
  fallback is splitting `forward_cache_latent` into an eager projection+write
  phase and a graphed attention phase — substantially more surgery, would
  replan.
- The mini-model bit-identical gate catches any correctness regression before
  the full model is touched.
- Bucket rollover / cache realloc invalidation (Change 4) is the main
  cross-sequence correctness risk; the probe's `_clear_graph_state` between runs
  exercises it.

---

## 7. Files changed

| file | change |
|---|---|
| `exllamav3/modules/mla.py` | graph-safe latent write (`index_copy_`); move `_decode_graph_set_T` to eager; add `_latent_graph_idx` buffer |
| `exllamav3/model/model_ls.py` | eager pre-replay sets T + cs on each MLA before `replay()`; realloc invalidation |
| `GLM/probe_decode_segment_graph.py` | minor API updates if needed |
| `GLM/experiment_result.md` | log results (mandatory) |

---

## 8. Expected outcome

Per `HANDOVER_decode_graph_sizing.md` §5 (honest ranges):
- Mini model: ~1.4-1.7x decode speedup (dispatch is ~69% of wall).
- Full model 8k: from 29.74 → ~38-45 tok/s (expected case).
- Full model 16k: from 23.05 → proportionally less (more inter-segment copy
  overhead is non-graphable), but still a meaningful win if dispatch dominates.

This is the largest single decode lever (Fable F1, priority 1) and the prereqs
are done. Closing Blocker 2 is the remaining work.
