# Handover: Fix GLM DSA Indexer State Across Prompt-Cache Reuse

**Date:** 2026-07-11  
**Status:** RESOLVED for concurrent shared-prefix requests; implementation pending commit at the time of this handover update
**Priority:** Production fix validated above the sparse-decode threshold
**Next session objective:** Replace the correctness-first contiguous hydration with a native paged indexer score kernel if higher concurrent decode throughput is required

## Concurrent ownership resolution (2026-07-11)

The remaining cross-conversation ownership hole is now fixed. For GLM caches
created with `max_batch_size > 1`, every full DSA indexer layer allocates an
FP32 indexer-K sidecar using the same physical page IDs as latent K/V. Page
sharing, private tails, copy-on-write, partial-page copies, defragmentation and
TP cache export therefore move the latent and indexer state together.

This follows the ownership model used by both local reference engines:

- vLLM inserts indexer K through `slot_mapping` into paged `kv_cache`, then
  scores/gathers it through the request `block_table` in
  `vllm/model_executor/layers/sparse_attn_indexer.py`.
- SGLang stores indexer K through `ForwardBatch.out_cache_loc` in the shared
  token-to-KV pool and reads it through the request's page mapping in
  `sglang/srt/layers/attention/dsa/dsa_indexer.py`.

ExLlamaV3's existing indexer score kernels still expect a contiguous K matrix.
For a concurrent row, the implementation gathers only that row's physical
pages into the existing address-stable workspace before score/top-k. This is a
minimal correctness-first bridge; a future direct paged score kernel can remove
the gather without changing cache ownership.

Focused CPU tests pass 29/29, including FP16 and quantized-cache sidecars. A
two-request CUDA minimodel probe proved two
shared physical prompt pages with refcount 2, independent private tails,
batched decode and three allocated indexer sidecars. The production 3.0bpw MUL1
8-GPU server then completed two simultaneous 35,893-token sparse requests in
43.4 seconds. One request performed cold prefill at 1248.5 tok/s / 28.75s TTFT;
the other reused 35,840 tokens / 140 pages and reached first token in 0.50s.
Both emitted 127 coherent tokens with no NUL, repetition collapse, CUDA error,
OOM or gather OOB, and the server remained healthy.

Gallama must configure both admission and backend capacity. Keep
`max_concurrent_requests` equal to
`backend_extra_args.max_batch_size` (both are 2 in the validated production
configuration). Increasing either value requires a server restart and enough
cache/VRAM for all live sequences. The 256k production cache adds 2.625 GB
decimal (about 2.56 GiB) total FP32 indexer-sidecar storage across the full
indexer layers. This allocation is fixed by cache capacity, not multiplied by
the configured concurrency after it is enabled.

## Resolution (2026-07-11)

The eager persistent indexer update now receives the true host-side token range,
overwrites `[cs:L]`, and sets `_glm_idx_kcache_len=L` instead of appending after
the previous request's length. Rebases invalidate cached top-k and gathered
latent derivatives. CUDA-graph row staging was left unchanged. A focused CPU
regression covers cold prefill, warm overwrite of a longer prior request,
decode continuation, shorter-branch truncation, stale-tail exclusion, and
derived-state invalidation; the full focused suite passed 21/21.

The exact failed Pi branch was replayed through Pi itself on the production
3.0bpw MUL1 8-GPU sparse stack with `use_prompt_cache=true` and
`use_partial_prompt_cache=false`:

- Cold no-cache control: 35,916 input / 889 output tokens, 1275.7 prefill tok/s,
  28.15s TTFT, 18.5 decode tok/s, coherent.
- Patched cached target: 35,949 input / 1,244 output tokens,
  `cache_tok=35584` / `cache_pg=139`, 1.83s TTFT, 18.6 decode tok/s, coherent.
- Second cached follow-up: 37,232 input / 1,879 output tokens,
  `cache_tok=35840` / `cache_pg=140`, 5.30s TTFT, 18.5 decode tok/s, coherent.

No numeric/list salad, repeated reasoning tags, phrase loop, NUL, gather OOB,
CUDA error, OOM, or runtime assert occurred. This promotes the minimal repair
for Meo's single-client same-conversation Pi workload. It does **not** prove
that arbitrary cross-conversation prompt-page revival is safe; the ownership
warning and durable designs later in this document still apply.

## Start here

The previous incident brief over-focused on partial-page prompt-cache reuse:

```text
GLM/GALLAMA_PARTIAL_PROMPT_CACHE_CORRUPTION_2026-07-11.md
```

Partial-page reuse remains unsafe and should stay disabled, but it is not the
main structural bug at 35k. The larger problem is that GLM's DSA indexer
K-cache is per-module state outside ExLlamaV3's paged prompt cache. Any full-page
prompt-cache hit can skip model forwards without restoring that indexer state.
The eager update path then appends recomputed suffix keys after the previous
request's length rather than writing them at their actual token positions.

Do not start the next session by merely adding
`use_partial_prompt_cache: false` and declaring success. That remains useful
defense-in-depth, but full-page reuse exercises the same unpaged-state bug.

## Confirmed root cause

### State ownership mismatch

The normal latent K/V cache is owned by ExLlamaV3's paged `Cache` and page
table. Full prompt pages can be revived by content hash, and partial-page reuse
copies registered `CacheLayer` tensors.

The DSA indexer K-cache is different:

```python
self._glm_idx_kcache = None
self._glm_idx_kcache_len = 0
```

It is allocated directly on each MLA module as one contiguous
`[max_tokens, head_dim]` tensor. It is not a `CacheLayer`, has no page ownership,
and is not part of prompt-page hash revive/copy operations.

The same broad ownership issue exists for other module-global GLM state:

- `_glm_idx_cached_topk`
- `_glm_idx_cached_topk_pos`
- `_glm_gather_cached_topk`
- `_glm_gather_cached_topk_pos`
- `_glm_gather_cached_latent`
- `_glm_gather_cached_L`
- `_b12x_cache`
- indexer/b12x CUDA graph static buffers and captures

The immediate corruption mechanism is clearest for `_glm_idx_kcache`.

### Reset only occurs at position zero

`MLA._glm_begin_sequence()` clears indexer/gather state and indexer graphs, but
the forward paths call it only when `cs == 0`.

Current relevant locations in `exllamav3/modules/mla.py`:

- `_glm_begin_sequence()`: around lines 2002-2026
- b12x decode reset: around lines 1581-1585
- b12x extend reset: around lines 1655-1660
- main latent forward reset: around lines 4032-4039

A full-page prompt-cache hit at 35k begins the first real forward at a nonzero
cache position such as:

```text
cs = 35584
```

Therefore no reset occurs and the module retains the prior request's indexer
cache and length.

### Full-page reuse skips indexer reconstruction

`Job.prefill()` and `_try_prefill_pipeline()` advance `seq.kv_position` over
fully cached pages without executing those tokens through the model.

Relevant locations in `exllamav3/generator/job.py`:

- pipeline full-page skip: around lines 1050-1066
- sequential full-page skip: around lines 1251-1272
- partial-page `Cache.copy_page()`: around lines 1289-1323

Full-page reuse references the paged latent cache and skips forward. It does not
call a module hook that restores `_glm_idx_kcache`. Partial-page `copy_page()`
also iterates only registered cache layers. Thus neither reuse mode restores the
DSA indexer cache.

### Eager path writes suffix keys at the wrong rows

`MLA._glm_indexer_forward()` computes true per-token positions. However,
`_glm_indexer_cache_update(k, persist)` does not receive those positions.

Current eager write in `exllamav3/modules/mla.py`, around lines 2695-2697:

```python
kc[self._glm_idx_kcache_len : self._glm_idx_kcache_len + s] = k
self._glm_idx_kcache_len += s
```

This is append order, not token position.

The graph-aware path immediately above it already uses position-indexed writes:

```python
rows = graph_cs.to(torch.long) + torch.arange(s, ...)
kc.index_copy_(0, rows, k)
```

Production 256k serving currently has prefill graphs and outer segment decode
graphs disabled, so cached suffix prefill takes the anomalous eager append path.

### Decode clamps the stale cache to the true sequence length

The DSA selection caller passes `L` as `select_limit`:

```python
topk = self._glm_indexer_forward(
    x, q_resid, params, persist, cache_only, L
)
```

Relevant call location: `exllamav3/modules/mla.py` around line 2485.

Inside `_glm_indexer_forward()`, around lines 3477-3485:

```python
k_cache = self._glm_indexer_cache_update(k, persist)
T_raw = k_cache.shape[0]
...
T = min(T_raw, max(0, int(select_limit)))
k_cache = k_cache[:T]
```

If stale `_glm_idx_kcache_len` exceeds the true write position, newly appended
rows land beyond `L` and are excluded by the clamp.

## Concrete failure arithmetic

The coherent cached `thanks` request had:

```text
input tokens: 35825
output tokens: 79
full-page cache hit on next turn: 35584 tokens = 139 * 256
```

At the end of that request, the module-global indexer length is approximately
the prior input plus generated continuation, subject to the generator's final
uncached-token convention. It is around 35903-35904, not 35584.

The next request starts suffix prefill at:

```text
cs = 35584
```

Instead of overwriting rows beginning at 35584, the eager path appends the
recomputed suffix at roughly 35904. Most of those appended rows lie beyond the
new request's true `L` and are invisible after selection clamps to `kc[:L]`.

Consequences:

1. Rows in the old shared prefix are approximately correct because the new
   request extends the same conversation.
2. Rows representing the new user question are either stale or mis-bound to
   older suffix tokens.
3. Decode continues appending with the same offset.
4. The newest generated reasoning remains outside the visible selection range.
5. The model opens coherently from the shared prefix, then progressively loses
   access to its question and recent reasoning and collapses into numeric/list
   fragments.

This matches the saved Pi failure substantially better than a generic sampling
or quantization explanation.

## Why previous checks missed it

### Dense decode below 32k

Production uses:

```text
GLM_DSA_GATHER_MIN_CTX=32768
```

Below this threshold, decode is dense and does not consume the DSA selection.
The 2026-07-06 16k Gallama correctness profile could expose a separate
partial-page issue but could not expose this sparse-selection desynchronization.

### Top-k wider than short contexts

The GLM indexer top-k is 2048. At contexts shorter than top-k, selection includes
all positions regardless of score quality. The earlier 1092-token full-page
cache test was therefore not a meaningful DSA cache-state gate.

### Cold replays reset correctly

Cold 35.9k replays start at `cs == 0`, call `_glm_begin_sequence()`, and rebuild
the indexer cache in order. They were coherent, as expected.

### Trivial warm-cache prompts are weak gates

Short replies such as `thanks` or `Say Ok` depend little on precise retrieval.
When the cached state comes from the same conversation, the old prefix rows are
also approximately correct. A substantive long-reasoning response is the first
reliable user-visible gate.

## Scope for the next session

### In scope

1. Add a low-overhead diagnostic invariant/tripwire.
2. Reproduce the mismatch once with full-page prompt reuse.
3. Implement position-indexed eager writes for the indexer K-cache.
4. Invalidate stale derived top-k/gather state when overwriting/rebasing.
5. Validate sequential same-conversation continuation above 32k.
6. Keep partial-page reuse disabled as defense-in-depth.
7. Record the remaining cross-conversation ownership hole explicitly.

### Separate but required follow-up

- Gallama must enforce `max_concurrent_requests=1` for the full streamed-body
  lifetime, including cancellation cleanup.
- Durable arbitrary prompt-page reuse needs paged ownership/restoration for
  indexer and b12x auxiliary state.

### Out of scope for the first patch

- Dense-only optimization
- MTP performance work
- Outer sparse decode graph promotion
- A full redesign of the page table
- Broad context/config sweeps
- Treating temperature changes as a correctness fix

## Phase 1: add the tripwire

Add a debug-only environment gate such as:

```text
GLM_IDX_CACHE_INVARIANT=1
```

At minimum, log on each full-indexer layer for:

- first prefill chunk of a job,
- first sparse decode token of a job,
- any mismatch.

Fields:

```text
layer
device
cs
seqlen
L
old_idx_kcache_len
write_start
write_end
new_idx_kcache_len
prefill_graph_active
segment_graph_active
cache_only
```

Expected invariant for the current append implementation:

```text
before suffix prefill update: old_idx_kcache_len should equal cs
after update: new_idx_kcache_len should equal cs + seqlen
after decode update: new_idx_kcache_len should equal L
```

On the failing warm-cache request, expect something like:

```text
cs=35584 old_idx_kcache_len≈35904
```

Add an optional fail-fast mode, for example:

```text
GLM_IDX_CACHE_INVARIANT_STRICT=1
```

Do not make the invariant unconditional until graph, MTP, and verifier paths are
accounted for.

The existing gather bounds error around `mla.py:4140-4155` already prints
`idx_kcache_len`; reuse that logging style.

## Phase 2: minimal position-indexed repair

### Required behavior

For eager persistent indexer updates, write each new key to its true token row:

```text
rows = positions
kc[rows] = k
idx_kcache_len = true end position
```

For the normal contiguous prefill/decode case:

```text
write_start = cs
write_end = cs + seqlen
kc[write_start:write_end] = k
_glm_idx_kcache_len = write_end
```

This must overwrite the cached page-boundary suffix instead of appending a
duplicate after the old request length.

### Suggested code shape

Change `_glm_indexer_cache_update()` so the eager path receives explicit write
position information. Two reasonable interfaces:

```python
_glm_indexer_cache_update(k, persist, positions=positions)
```

or:

```python
_glm_indexer_cache_update(k, persist, write_start=cs)
```

`_glm_indexer_forward()` already normalizes `positions` to true per-token
positions before both cache-only and score paths. Passing those positions is the
least ambiguous option and also handles decode.

Avoid adding a per-token device-to-host synchronization merely to update the
Python length counter. Prefer an already available host `cs`, `L - s`, or a
host-side cache-seqlen helper. If this is awkward, accept one synchronization in
the diagnostic patch first, prove correctness, then remove it before the speed
gate.

### Length semantics

Do not use `max(old_len, write_end)` for a request rebase. A new branch can be
shorter than the previously served sequence, and stale tail rows must become
invisible. After an ordered eager update, the logical length should be:

```text
_glm_idx_kcache_len = write_end
```

Multi-chunk prefill advances monotonically, so each chunk sets the exact current
end. Decode then advances by one.

### Derived-state invalidation

When `write_start < old_idx_kcache_len`, the update is overwriting/rebasing old
state. Clear at least:

```python
self._glm_idx_cached_topk = None
self._glm_idx_cached_topk_pos = -1
self._glm_dsa_gather_cache_clear()
```

Do not discard `_glm_idx_kcache` itself or graph captures solely because rows
are overwritten; its base address remains stable. Reassess any tail graph whose
correctness depends on captured logical length rather than a live length input.

### Preserve graph paths

The prefill/segment graph paths already use position-indexed `index_copy_` and
have separate live-length staging. Do not mechanically replace them with the
eager implementation.

Add focused coverage for:

- eager cold prefill,
- eager warm suffix overwrite,
- eager decode append after overwrite,
- shorter-branch truncation,
- existing graph path unchanged.

### Cache-only path

`cache_only=True` currently calls `_glm_indexer_cache_update(k, persist)` and
returns before scoring. It must receive the same write position as the normal
path. This matters for dense prefill/decode and MTP helper paths that keep the
indexer cache synchronized without selecting.

## Phase 3: controlled reproduction matrix

This is a correctness attribution matrix, not a performance sweep. Run each
long model process in tmux with persistent logs.

### A. Pre-patch proof

Configuration:

```yaml
use_prompt_cache: true
use_partial_prompt_cache: false
```

Enable the invariant logger. Use full-page reuse and the exact substantive Pi
prompt above 32k.

Expected result before the code patch:

- full-page `cache_tok` around 35584,
- `old_idx_kcache_len != cs` at suffix prefill,
- generation fails or internal position mapping is demonstrably wrong.

### B. No-cache control

Configuration:

```yaml
use_prompt_cache: false
use_partial_prompt_cache: false
```

Expected:

- `cs=0` cold rebuild,
- invariant holds throughout,
- coherent substantive response,
- roughly cold-prefill TTFT (~28s at the observed 35.9k setting).

### C. Patched production candidate

Configuration:

```yaml
use_prompt_cache: true
use_partial_prompt_cache: false
```

Expected:

- full-page cache hit retained,
- cached suffix overwrites at true positions,
- post-update indexer length equals `L`,
- substantive response remains coherent for at least 256 output tokens,
- a second nontrivial follow-up also remains coherent.

Run only these attribution points. Do not add dense/sparse/chunk/tile sweeps.

## Exact serving setup for the gate

Model:

```text
/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1
```

Gallama profile:

```text
/home/remichu/gallama/model_config.yaml
```

Placement:

```text
GLM/glm5_2_placement_8gpu_3bpw_256k.yaml
```

Runtime:

```text
/home/remichu/miniconda3/envs/exl_glm
```

Use the production UUID GPU order, FP16 paged cache, 256000 max sequence/cache,
max chunk 2048, and existing sparse stack. Keep:

```text
GLM_DSA_GATHER_MIN_CTX=32768
GLM_PREFILL_PIPELINE=1
GLM_PREFILL_PIPELINE_GRAPH=0
GLM_PREFILL_PIPELINE_SYNC_SEGMENT=1
GLM_DECODE_SEGMENT_GRAPH=0
EXL3_INT8_GEMV=1
```

The server is currently stopped. Launch it in a new named tmux session and log
both manager and app output. Ensure no other Pi/test agents use ports 8000/8001
during the controlled gate.

## Required measurements and quality evidence

For every API/model run, record both prefill and decode even though correctness
is the primary goal:

- input/prompt tokens,
- cached full pages/tokens,
- uncached suffix tokens,
- prefill tok/s,
- TTFT,
- decode tok/s,
- output tokens,
- temperature/sampling,
- stop reason,
- generated reasoning/text symptoms,
- invariant lines from representative full-indexer layers,
- any CUDA/runtime errors.

A speed result is invalid without the generated text quality assessment.

## Acceptance gates for the minimal patch

The patch is acceptable for the single-client continuation case only if all of
the following pass:

1. Warm suffix prefill writes indexer keys at true positions.
2. `_glm_idx_kcache_len == cs + seqlen` after every eager update.
3. `_glm_idx_kcache_len == L` after every normal sparse decode update.
4. Full-page reuse remains enabled and reports the expected cache hit.
5. Exact failed Pi prompt produces at least 256 coherent output tokens.
6. A second substantive follow-up is also coherent.
7. No numeric/list salad, repeated reasoning tags, NULs, or phrase loop.
8. No gather OOB, CUDA assert, OOM, or graph-address failure.
9. Cold/no-cache control remains coherent.
10. Prefill and decode throughput are reported for cached and cold controls.
11. Focused tests and `py_compile` pass.
12. Changes and experiment results are committed.

Do not claim arbitrary cross-conversation prompt-cache safety from this gate.

## Remaining cross-conversation hole

Position-indexed writes repair the observed Gallama/Pi pattern when the
module-global cache still represents the same conversation prefix. They do not
make module state correspond to arbitrary pages revived from the global page
table.

Example failure mode:

1. Request A leaves `_glm_idx_kcache` for conversation A.
2. Request B causes the page table to retain pages for conversation C or a
   shared system prefix.
3. Request C revives full pages by hash.
4. The module-global indexer rows still belong to whichever request last ran,
   not necessarily the revived physical pages.

Exact page-token equality guarantees equal indexer keys only if the module rows
actually came from that exact prefix. The current cache has no ownership proof.

Until durable restoration exists:

- treat position-indexed repair as single-client/same-conversation support,
- enforce one active request and no interleaving,
- consider restricting full-page reuse to the last served sequence lineage,
- use `use_prompt_cache: false` for arbitrary multi-client correctness if the
  lineage cannot be proven.

## Durable design options

### Option 1: make auxiliary state paged cache state

Represent indexer keys as cache-owned per-page tensors keyed by the same physical
page indices/block table as latent K/V. Full-page revive then naturally selects
the corresponding indexer page, and partial copy can copy it explicitly.

Complication: current indexer scoring expects a contiguous logical
`kc[:T]`. It would need either:

- block-table-aware scoring,
- a logical contiguous gather before scoring,
- or a cache-layer abstraction that materializes the logical view efficiently.

The b12x packed cache needs equivalent ownership or restoration.

### Option 2: restore module-contiguous state on job allocation

Keep the fast contiguous module cache, but add generator/cache hooks that restore
each revived prompt page's auxiliary indexer/b12x rows into logical positions
before suffix prefill.

Requirements:

- auxiliary data stored per physical/hash page,
- TP-aware page copy/restore,
- correct handling of partial pages,
- explicit invalidation on page eviction/reuse,
- no hidden host synchronization in the decode hot path.

### Option 3: last-sequence lineage guard

As an interim production policy, allow full-page skipping only when the revived
page-hash chain exactly matches the last sequence for which module-global
auxiliary state is still resident. Otherwise recompute from position zero or
from the first unproven page.

This is less general but much cheaper than a full page-aware scorer and fits the
single-user Pi conversation workload.

Store enough lineage metadata to prove the match; do not infer safety from
`cs > 0` alone.

## Separate Gallama concurrency fix

The incident trace routed request `8a681b7a` to port 8001 while failed streaming
request `a5fd0b6a` was still active. This must be fixed independently.

Likely issue: the outer manager releases/decrements the instance slot when the
streaming response object or headers are returned rather than after the streamed
body finishes or cancellation cleanup completes.

Required behavior when `max_concurrent_requests=1`:

- instance remains busy for the complete generation stream,
- new requests queue or select another instance,
- disconnect triggers child cancellation and waits for cleanup,
- only then does the instance become selectable,
- health GETs do not consume a generation slot.

Do not use overlapping requests in the DSA cache fix gate.

## Partial prompt-cache policy

Keep this in production regardless of the indexer append fix:

```yaml
use_prompt_cache: true
use_partial_prompt_cache: false
```

Reason:

- partial-page reuse had a separate reproduced corruption signature at short
  context on 2026-07-06,
- `_b12x_cache` and other auxiliary state are also not included in partial
  `Cache.copy_page()`,
- the performance cost is at most 255 recomputed tail tokens,
- full-page caching provides nearly all practical conversation-cache benefit.

Do not treat this setting as the fix for the full-page DSA indexer bug.

## Suggested focused tests

### Cache-update unit test

Create a small deterministic tensor test for the position-indexed update helper:

1. Cold write positions `[0, 1, 2, 3]`; verify rows and length 4.
2. Simulate prior length 10.
3. Warm suffix recompute positions `[4, 5, 6]`; verify rows 4-6 are overwritten,
   rows 10+ are untouched/invisible, and logical length becomes 7.
4. Decode write position `[7]`; verify length 8.
5. Rebase to a shorter branch and verify stale tail is excluded.

### Model-level invariant probe

Add or extend a GLM probe that performs:

- cold prompt,
- coherent generation,
- same-conversation full-page cached continuation,
- captures representative layer indexer rows/length before and after suffix
  prefill,
- compares expected row positions with actual writes.

Use a context above 32768 and a substantive generation. Short contexts and
`Say Ok` are insufficient.

### Concurrency regression test

In Gallama, use a fake/slow streaming backend:

- start request A,
- while A is streaming, submit request B,
- assert B is not routed to the same max-concurrency-1 instance,
- cancel A,
- assert B starts only after cleanup releases the slot.

This test does not need the 744B model.

## Files likely to change

Minimal ExLlamaV3 repair:

```text
exllamav3/modules/mla.py
tests/... focused GLM indexer cache test
GLM/experiment_result.md
```

Production safety config:

```text
/home/remichu/gallama/model_config.yaml
```

Gallama overlap fix, separately:

```text
/home/remichu/work/ML/gallama/src/gallama/server.py
/home/remichu/work/ML/gallama/src/gallama/server_management.py
/home/remichu/work/ML/gallama/src/gallama/request_handler.py
/home/remichu/work/ML/gallama/tests/unit/...
```

Inspect actual ownership before choosing the Gallama file; do not change all
three speculatively.

## Rollback and safety

- Keep the position-indexed change small and behind focused tests first.
- A debug env may retain the old append path briefly for A/B, but do not leave
  unsafe append behavior as the production default after validation.
- Immediate rollback for serving is `use_prompt_cache: false`.
- Keep partial reuse disabled.
- Keep outer sparse segment graph disabled at 32k+ per current production
  correctness policy.
- Preserve unrelated dirty worktree changes.

## Experiment tracking and commit requirements

After every probe, API correctness run, or benchmark, append to:

```text
GLM/experiment_result.md
```

Record:

- exact command and tmux/log names,
- code commit/diff under test,
- model and placement,
- CUDA UUID order,
- cache size, prompt length, cached pages/tokens, chunk size,
- sparse/indexer/pipeline flags,
- invariant output,
- both prefill and decode timing,
- generated text quality,
- conclusion and next action.

Commit each completed code/test/docs step. Stage only files belonging to this
task; the worktree contains unrelated user changes.

## Recommended next-session sequence

1. Read this handover and the latest relevant experiment entries.
2. Inspect current dirty worktree; do not overwrite unrelated changes.
3. Add `GLM_IDX_CACHE_INVARIANT` logging only.
4. Run one warm full-page reproduction with partial reuse off.
5. Confirm `old_idx_kcache_len != cs` at cached suffix start.
6. Commit the instrumentation/proof.
7. Implement position-indexed eager writes and length rebasing.
8. Add focused tests and run syntax/unit gates.
9. Run cold no-cache control and patched cached candidate in isolated tmux
   sessions.
10. Require two substantive coherent turns above 32k.
11. Update experiment results and commit the minimal fix.
12. Only then begin the separate Gallama streamed-concurrency repair or durable
    auxiliary paging design.

## Success definition

The next session is successful when the following statement is supported by
logs and tests:

> On the production 3.0bpw MUL1 sparse stack above 32k, a same-conversation
> full-page prompt-cache hit rebases the DSA indexer cache by true token
> position, maintains `_glm_idx_kcache_len == L`, and produces two consecutive
> substantive coherent Pi responses while preserving full-page cache speed.

Anything less is still diagnosis or an interim workaround, not a production
fix.

## Reference evidence

- Saved failed Pi session:
  `/home/remichu/.pi/agent/sessions/--home-remichu--/2026-07-11T10-18-21-986Z_019f50af-6da2-7299-a2e3-b39494676f47.jsonl`, lines 125-126
- Verbose Gallama log:
  `/home/remichu/logs/glm52-3bpw-repro-exlglm-launch-20260711.log`
- Existing incident brief:
  `GLM/GALLAMA_PARTIAL_PROMPT_CACHE_CORRUPTION_2026-07-11.md`
- Experiment corrections:
  `GLM/experiment_result.md`, entries beginning near lines 17779 and 17903
- Current diagnostic commits:
  - `9aa230a` — initial healthy-server reproduction
  - `c5037f0` — recurring failure and cache/overlap diagnosis
  - `deb29f3` — expert incident brief

The Gallama server was stopped after the incident and is not occupying ports
8000/8001 or model VRAM.
