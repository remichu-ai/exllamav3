# Next Phase: Make the b12x Fast Path Serving-Safe (gallama)

**Status:** Planning / not started
**Date:** 2026-07-01
**Owner:** Meo
**Prerequisite read:** `exllamav3/modules/mla.py` (the `MLA` module), this file's "Evidence" section.

## TL;DR

The b12x FP8 MLA fast path (the ~691 tok/s prefill + ~24 tok/s decode benchmark
numbers) **works correctly for a single sequence per process** (all benchmark
scripts) but **crashes on the 2nd request in a serving engine** (gallama) with
`CUDA error: device-side assert` / scatter-gather `index out of bounds`.

The expensive, structurally-hard parts are **already serving-safe**. The
remaining gap is **indexer state hygiene at sequence boundaries** — a finite,
findable set of per-layer Python attributes that are reset inconsistently (or
not at all) across the three forward paths. This is a small, contained fix.

## What "b12x" is

A custom fused **FP8** MLA attention kernel for Blackwell SM120
(`b12x.attention.mla.kernel.run_unified_decode` / `run_unified_prefill`), plus
CUDA-graph wrappers that remove per-launch CPU dispatch overhead (~376 us/layer).

Two variants:
- **b12x decode** (`GLM_MLA_B12X_LATENT=1`, `GLM_B12X_DECODE_GRAPH=1`): single
  new token; reads from a persistent uint8 FP8 cache mirror.
- **b12x extend / prefill** (`GLM_MLA_B12X_EXTEND=1`): the prefill chunk; sparse
  only (needs `GLM_DSA_SPARSE=1` + an indexer selection). Source of the 691 tok/s.

## Current serving config (working, slow)

gallama `~/gallama/model_config.yaml` `_global.env` for stable serving uses ONLY:
```yaml
GLM_MLA_MODE: latent      # REQUIRED (57x smaller KV cache)
GLM_MLA_ABSORBED: "0"
```
This is the dense BF16 latent path. Measured (3.0bpw, 7-GPU):
- decode ~20 tok/s, prefill ~300-460 tok/s.

## Target (the numbers to recover for serving)

| Path | decode | prefill @8k |
|---|---|---|
| Serving today (dense) | ~20 | ~300-460 |
| Benchmark (b12x) | 24.10 | 691 |
| After fix (goal) | ~24 | ~691 |

## Why it crashes on request 2 (the actual bug)

The b12x decode buffers themselves are **stable** — allocated once per layer,
sized for `max_tokens`, never reallocated:
- `_b12x_cache` (uint8 FP8 mirror), `_b12x_storage` (scratch), `_b12x_idx`
  (selection indices), `_b12x_static_q/_active` (graph inputs), `_b12x_plan`.
=> The b12x decode CUDA graph's baked-in pointers do NOT go stale across
   requests. (My initial "stale graph pointer" hypothesis was WRONG.)

The per-sequence mutable state is the **DSA indexer's** key cache:
`_glm_idx_kcache`, `_glm_idx_kcache_len`, `_glm_idx_cached_topk`,
`_glm_idx_amortize_counter`. On a fresh sequence (`cs == 0`) this must be
cleared, and any captured graphs that baked in the `_glm_idx_kcache` base
address (`_idx_tail_graphs`, `_idx_score_graph`) must be invalidated.

### The structural gap: no sequence-begin hook, inconsistent resets

There is **no generator-level "begin sequence" callback**. Each forward path
does its own ad-hoc `if cs == 0:` reset inline, and they are INCONSISTENT:

| Path (line in mla.py) | resets `_glm_idx_kcache` | resets counter/cached_topk | invalidates score/tail graphs |
|---|---|---|---|
| b12x decode (858) | YES | YES | ? |
| b12x extend (934) | YES | NO | NO |
| dense latent (1911) | YES | NO | NO |

The realloc of `_glm_idx_kcache` (line 1351-1354) DOES invalidate
`_idx_tail_graphs` / `_idx_score_graph` when the buffer address changes — but
only if the buffer is actually reallocated. If it is NOT reallocated (address
stays the same) but contains stale rows from the previous sequence, the graphs
replay against stale data -> OOB / garbage.

## The fix (two options)

### Option A — Minimal, contained (recommended first)
Centralize the per-sequence reset into one MLA method:

```python
def _begin_sequence(self):
    """Reset all per-sequence mutable indexer/graph state. Called at cs==0."""
    self._glm_idx_kcache = None
    self._glm_idx_kcache_len = 0
    self._glm_idx_cached_topk = None
    self._glm_idx_amortize_counter = 0
    self._idx_tail_graphs = {}
    self._idx_tail_outs = {}
    self._idx_score_graph = None
    # also reset b12x graph caches if they read indexer base addresses
    self._b12x_graph = None
    self._b12x_graph_pv = None
    self._idx_graph = None
```

Then replace the scattered `if cs == 0: self._glm_idx_kcache = None` blocks
(lines 857, 933, 1910) with one `if cs == 0: self._begin_sequence()`.

### Option B — Proper (the real fix)
Add a `begin_sequence()` / `new_request()` callback in the generator
(`exllamav3/generator/job.py`, where `kv_position == 0` is known at prefill
start) that walks every layer and calls a uniform reset hook. This makes it
robust to future per-layer mutable state instead of relying on each forward
path remembering to reset.

Do A first to prove the hypothesis, then B for maintainability.

## How to VERIFY the fix (per-flag bisection)

After implementing the reset, re-enable the b12x flags incrementally in gallama
and send **2 requests** each. The fix passes when request 2 no longer crashes.

Bisect order (each adds one flag):
1. `GLM_MLA_B12X_LATENT=1` + `GLM_B12X_DECODE_GRAPH=1` (dense b12x decode, no DSA)
2. + `GLM_DSA_SPARSE=1` (sparse selection, no graph)
3. + `GLM_IDX_DECODE_GRAPH=1`
4. + `GLM_IDX_SCORE_KERNEL=1` + `GLM_IDX_SCORE_GRAPH=1`
5. + `GLM_MLA_B12X_EXTEND=1` (prefill fast path)

Whichever step first introduces a request-2 crash isolates the exact broken
reset. Then benchmark single-prompt speed at that flag level to confirm no
regression, then run a multi-request (5+) stress to confirm serving stability.

## Evidence (file:line references into this repo's mla.py)

- `_ensure_b12x_decode_plan` allocates once, sized for max_tokens: line ~666-693
- `_ensure_b12x_cache` (stable uint8 FP8 cache): line ~768-778
- `_b12x_decode_graphed` (capture/replay, fixed-address inputs): line ~709-766
- b12x decode `cs==0` reset: line 857-859
- b12x extend `cs==0` reset: line 933-934
- dense latent `cs==0` reset: line 1910-1911
- `_glm_indexer_cache_update` realloc invalidates tail/score graphs: line 1351-1354

## Notes

- The 3090s (SM86) in the 7-GPU rig do NOT support the SM120 FP8 kernel, so on
  those layers the b12x path is never taken (it self-gates via
  `_b12x_latent_capable(device)`). The serving fix only needs to be correct on
  the SM120 layers; the slow GPUs already fall back to torch.
- Per AGENTS.md: do NOT propose layer-placement changes (paused until more
  3090s arrive). This fix is orthogonal to placement.
