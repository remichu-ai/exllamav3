# Handover: GLM RAM-L2 second-prompt corruption

**Date:** 2026-07-14 +08

**Status:** Production repair promoted after graph-off Gate A and two fresh graph-on processes; 48-GiB RAM L2 re-enabled; `kv_ram` result/log observability implemented and validated

**Priority:** Retain the validated production lifecycle and its host-RAM observability

**Next-session objective:** Monitor normal production use; reopen only for a new stale/empty follow-up or an inconsistent `kv_ram` counter

## 2026-07-15 implementation and validation update

The minimal repair is now implemented in `Model.prefill_pipeline()`: it begins
the restored-cache lifecycle against `chunk_params[0]`, keeps input preparation,
the complete segmented wavefront, and recurrent-state advancement inside
`try`, and finishes the restore in `finally`. No deferred-write, MTP, placement,
or cache policy changed.

Focused regression coverage was added for:

- first-chunk-only restore metadata and eager-graph guard propagation;
- pending-event cleanup after both normal return and injected pipeline failure;
- preservation of the restored prefix, partial suffix row, and following decode
  row while the incomplete page remains absent from the paged sidecar.

The final combined ExLlamaV3 suite passed **76/76**. Static `py_compile` and
`git diff --check` also passed.

Runtime Gates A/B used the production 3.1bpw HQ8 model, exact
`25/23/6/5/5/5/5/4 + epilog cuda:0` 256k placement, 256,256 Q8 slots, 48-GiB
RAM L2, 1,024 chunk, full prompt cache, partial reuse off, F7 graph off with
segment sync, and the production sparse stack. Both used fresh Gallama
processes and fresh forks of the saved Pi lineage.

- Gate A, outer graph off: coherent cached sparse turns at 35,359 and 36,103
  input tokens; `6088.0 / 18.8` and `11056.5 / 19.0` prefill/decode tok/s.
- Gate B fresh process 1, outer graph on: coherent cached sparse turns at
  35,358 and 35,987 input tokens; `6276.4 / 24.2` and `13103.6 / 23.6`
  prefill/decode tok/s.
- Gate C fresh process 2, exact permanent main profile with outer graph on:
  coherent cached sparse turns at 35,927 and 36,502 input tokens;
  `5569.7 / 24.1` and `14118.4 / 23.7` prefill/decode tok/s.

All six cached sparse answers addressed the newest suffix. None reproduced
the stale Herdr response, empty one-token output, immediate EOS, phrase loop,
NUL, CUDA error, or gather OOB. Cached-token/page counters prove full-page
GPU-L1 activation under the host-enabled path. Exact commands, TTFTs, timed
decode walls, outputs, session paths, and logs are in `GLM/experiment_result.md`.

Gate C passed and promoted the repair. The permanent main Gallama profile now
keeps `host_kv_cache_size_gb: 48` and the outer graph enabled.

Follow-on observability now distinguishes actual host-RAM reuse from total
prompt-cache reuse. `Job` accumulates only
`PageTable.last_host_admission["restored_pages"]`, preserves the count across
requeue, and emits `kv_ram_pages` plus `kv_ram_tokens` in the final result.
Gallama propagates both fields through `GenerationStats` and includes
`kv_ram_tok` / `kv_ram_pg` in every compact generation stats line, including
zero. A real CPU spill/evict/restore regression and the combined F7 suites
passed; cache policy and transfer behavior are unchanged.

Final commits are `fdf08e0` (F7 restore lifecycle) and `61e6cc8` (ExLlamaV3
Job result counters); Gallama propagation/logging is `7c5a23a`. A fresh exact
permanent `glm-5.2` process runs in tmux `glm-ram-l2-prod` with file logging,
advertised the 48-GiB/256,256-slot profile as healthy, and completed a live
21-token prompt with 120 completion tokens coherently. Its captured compact line
reported `pref 64.7 tok/s`, `gen 24.8 tok/s`, and
`kv_ram_tok 0 | kv_ram_pg 0`. The deployed API path accepted the new fields
without error; nonzero host restore is covered by the real spill/evict/restore
Job regression and Gallama's 20-test focused suite.

## Executive summary

The latest Pi session proves that GLM-5.2 follow-up inference is broken on the
new 256k serving stack:

- A user prompt asking how quicksort works received an old Herdr-related reply.
- A second attempt after a fresh Gallama restart emitted one token and no text.

There is a concrete RAM-L2 lifecycle hole in ExLlamaV3. Host-cache admission
publishes restored-page metadata through `Model.on_cache_pages_restored()`, but
`Model.prefill_pipeline()` does not consume that metadata. Normal
`Model.prefill()` and `Model.forward()` do. Because Gallama enables the F7
prefill pipeline, the restored event survives suffix prefill and is consumed
too late by the first decode forward. With deferred paged-indexer writes, an
incomplete suffix page is not yet canonical in the paged sidecar. Late
rehydration can therefore overwrite or ignore the just-computed follow-up
suffix state, matching the observed stale-answer symptom.

This is not the whole diagnosis. The second failure occurred after Gallama was
restarted with `host_kv_cache_size_gb=0.0`. The current profile also enables
the outer decode segment graph, while both the successful July 11 35k Pi
prompt-cache gate and the July 14 RAM-L2 Phase 6 gate explicitly ran with the
outer graph disabled. Treat outer-graph prompt-cache reuse as a separate,
unvalidated interaction. Do not claim that the pipeline patch alone repairs
the complete production stack until the prescribed A/B passes.

## User-visible evidence

Session file:

```text
/home/remichu/.pi/agent/sessions/--home-remichu--/2026-07-11T10-19-39-779Z_019f50b0-9d83-7797-96e9-7689f91b72bc.jsonl
```

Relevant records:

| JSONL line | Local time (+08) | Event | Result |
|---:|---|---|---|
| 125-126 | 2026-07-14 23:18:08-23:18:32 | User: `thanks` | Coherent 18-token answer |
| 127-128 | 2026-07-14 23:18:45-23:18:57 | User: `do u know how quicksort work, tell me` | Wrong stale reply about the old Herdr document |
| 129-130 | 2026-07-14 23:20:58-23:21:22 | Fresh branch after Gallama restart: `thanks` | Coherent 18-token answer |
| 131-132 | 2026-07-14 23:21:53-23:21:54 | User: `do u know how quicksort work` | `output=1`, empty assistant content, normal `stop` |

The stale reply is not ordinary GLM prefill nondeterminism. It is semantically
from an earlier branch and ignores the new user suffix. The empty one-token
reply is less diagnostic by itself, but its repeatable first-request/second-
request shape makes it a correctness failure, not a usable quality draw.

## Serving state observed during diagnosis

At 23:19, Gallama started a fresh model process whose encoded model spec
resolved:

```text
host_kv_cache_size_gb=0.0
use_prompt_cache=true
use_partial_prompt_cache=false
max_batch_size=1
max_chunk_size=1024
cache_size=256256
cache_quant=Q8
```

The current `/home/remichu/gallama/model_config.yaml` main `glm-5.2` entry has:

```yaml
# host_kv_cache_size_gb: 48
env:
  GLM_DECODE_SEGMENT_GRAPH: "1"
  GLM_DECODE_SEGMENT_GRAPH_SEGMENTED: "1"
  GLM_DECODE_SEGMENT_GRAPH_CAPTURE_BC: "1"
  GLM_PREFILL_PIPELINE: "1"
  GLM_PREFILL_PIPELINE_GRAPH: "0"
  GLM_PREFILL_PIPELINE_SYNC_SEGMENT: "1"
backend_extra_args:
  max_batch_size: 1
  max_chunk_size: 1024
  use_prompt_cache: true
  use_partial_prompt_cache: false
```

The placement remains:

```text
GLM/glm5_2_placement_8gpu_3p1_q8_256k_l2.yaml
25/23/6/5/5/5/5/4 + epilog cuda:0
```

The Gallama process was no longer running at the end of the diagnosis. Check
current process/config state rather than assuming this snapshot is still live.

## Confirmed code-path defect: restored metadata bypasses F7 prefill

### 1. Host admission publishes a restore event

`PageTable._allocate_pages_host_l2()` computes the reusable full-page prefix.
For any cached prefix, including a pure GPU-L1 hit while the host store is
enabled, it calls:

```python
model.on_cache_pages_restored(
    id(cache),
    physical_pages,
    logical_positions,
)
```

Current location:

```text
exllamav3/generator/pagetable.py:677-692
```

### 2. The model invalidates derived state and records pending metadata

`Model.on_cache_pages_restored()`:

- stores metadata in `model._restored_cache_pages[cache_id]`;
- calls every module's restore hook;
- invalidates outer graph objects whose names begin with `_ls_graph_`,
  `_tv_graph_`, or `_prefill_graph_seg_`.

`MLA.on_cache_pages_restored()` clears request-derived mirrors and graph state,
including `_glm_idx_kcache_len`, cached top-k/gather state, b12x mirrors, and
indexer graphs. The address-stable `_glm_idx_kcache` allocation remains.

Current locations:

```text
exllamav3/model/model.py:194-216
exllamav3/modules/mla.py:718-755
```

### 3. Normal forward paths consume the pending event correctly

`Model.prefill()` and `Model.forward()` call:

```python
restored_cache_id = self._begin_restored_cache_forward(params)
...
self._finish_restored_cache_forward(restored_cache_id)
```

The begin hook adds `_glm_host_pages_restored` to the live params and forces
the first resumed forward eager with `disable_decode_segment_graph=True`.
Indexer and latent mirror hydration can then happen before new suffix state is
used.

Current locations:

```text
exllamav3/model/model.py:219-269
exllamav3/model/model.py:307-340
```

### 4. F7 `prefill_pipeline()` omits the lifecycle entirely

`Job._try_prefill_pipeline()` sends every remaining suffix, including a
single short chunk, directly to:

```python
model.prefill_pipeline(chunk_input_ids, chunk_params, ...)
```

`Model.prefill_pipeline()` currently prepares inputs and dispatches the
segmented wavefront without calling either restore lifecycle hook.

Current locations:

```text
exllamav3/generator/job.py:1000-1134
exllamav3/model/model.py:273-304
```

Therefore the pending restore survives prompt-suffix prefill.

### 5. The first decode consumes the event too late

The next normal `Model.forward()` consumes the pending event. For a host-enabled
batch-one generator, `glm_paged_indexer_cache=True` and
`glm_paged_indexer_deferred_write=True`. In
`MLA._glm_indexer_cache_update()`:

- deferred writes publish only complete page ranges to the paged indexer
  sidecar;
- a partial follow-up suffix page remains only in the module-contiguous
  workspace until it is complete;
- restore hydration reads the canonical paged prefix up to `write_start`.

If hydration happens at first decode instead of at suffix-prefill start, the
read can include an incomplete sidecar page and overwrite the correct suffix
rows that were just computed. Sparse selection then underweights or loses the
new user turn, producing a stale answer or immediate EOS.

Current locations:

```text
exllamav3/modules/mla.py:2825-2987
exllamav3/modules/mla.py:3630-3658
```

## Minimal RAM-L2 fix

Consume the restore event on the first pipeline chunk before inputs are
prepared or any segment runs, and clear it after the whole wavefront finishes.
Use `try/finally` so a failed pipeline cannot leak the event into an unrelated
later decode/request.

Target file:

```text
exllamav3/model/model.py
```

Intended shape:

```python
@torch.inference_mode
def prefill_pipeline(
    self,
    chunk_input_ids: list[torch.Tensor],
    chunk_params: list[dict],
    mtp_capture: bool = False,
):
    restored_cache_id = self._begin_restored_cache_forward(chunk_params[0])
    try:
        chunk_inputs = [
            self.prepare_inputs(ids, params)
            for ids, params in zip(chunk_input_ids, chunk_params)
        ]
        y = self.prefill_segmented_pipeline(
            chunk_inputs,
            chunk_params,
            mtp_capture=mtp_capture,
        )
        advance_recurrent_states(
            chunk_input_ids[-1],
            chunk_params[-1],
            self,
        )
        return y
    finally:
        self._finish_restored_cache_forward(restored_cache_id)
```

Important constraints:

- `chunk_input_ids` and `chunk_params` are expected to be nonempty at this
  call site. Do not add speculative behavior unless a test proves it is needed.
- Attach `_glm_host_pages_restored` only to the first logical chunk. Each
  segment processes that chunk before later chunks for the same module, so the
  prefix is hydrated once and subsequent chunks append normally.
- Preserve existing MTP capture and recurrent-state behavior exactly.
- Do not change deferred page-write policy as a workaround. It is important to
  RAM-L2 transfer cost and was already validated in Phase 6.

## Separate unresolved interaction: GPU-L1 prompt cache plus outer graph

The fresh host-disabled process still failed on its second request. The RAM-L2
restore lifecycle is not active when `host_kv_cache_size_gb=0`, so that symptom
cannot be attributed to host transfer or the pending host-restore event.

The leading suspect is ordinary full-page GPU prompt-cache reuse with the outer
decode segment graph enabled:

- current Gallama: `GLM_DECODE_SEGMENT_GRAPH=1`;
- July 11 successful 35k Pi cached continuation: outer decode graph off;
- July 14 RAM-L2 Phase 6 r10: outer segment graph off;
- the 256k production gate validated fresh-process speed/coherence, not a
  multi-turn prompt-cache continuation.

Do not silently fold this into the pipeline patch. First validate the RAM-L2
fix with the outer graph off. Then run exactly one matched outer-graph-on A/B.
If graph-on fails, instrument/invalidate ordinary L1 prompt-cache activation
separately. Likely requirements are:

- invalidate/rebuild request-derived outer graph captures on a full-page
  prompt-cache rebase;
- force the first resumed decode eager;
- preserve same-lineage module-contiguous indexer and b12x prefix state when no
  paged indexer sidecar exists;
- do not reuse the host restore hook unchanged for GPU-only short-context
  serving, because it clears canonical mirrors that cannot be reconstructed
  without the paged sidecar.

Until a controlled A/B localizes this, the exact GPU-only graph fix is not yet
proven.

## Immediate safe rollback

For manual serving before the repair is validated:

```yaml
# host_kv_cache_size_gb: 48
env:
  GLM_DECODE_SEGMENT_GRAPH: "0"
backend_extra_args:
  use_prompt_cache: true
  use_partial_prompt_cache: false
```

Restart Gallama after changing model configuration. This matches the broad
policy used by the previously successful 35k prompt-cache continuation.

If correctness remains bad, use the stronger temporary rollback:

```yaml
backend_extra_args:
  use_prompt_cache: false
  use_partial_prompt_cache: false
```

That sacrifices follow-up TTFT but removes cross-request GPU page reuse while
the issue is repaired.

## Focused tests to add before a model run

### Test 1: pipeline consumes restored metadata

Add a CPU test around a bare/mocked `Model`:

1. Publish restored metadata with `on_cache_pages_restored()`.
2. Call `prefill_pipeline()` with two chunk parameter dictionaries.
3. Observe inside the mocked segmented pipeline that the first chunk contains
   `_glm_host_pages_restored` and `disable_decode_segment_graph=True`.
4. Verify the second chunk does not independently request hydration.
5. Verify `_restored_cache_pages` is empty after return.
6. Make the mocked pipeline raise and verify `try/finally` still clears the
   pending event.

Likely file:

```text
tests/test_host_page_store.py
```

### Test 2: partial suffix is not overwritten at first decode

Build a focused indexer-sidecar test:

1. Seed at least one complete cached page in the paged indexer sidecar.
2. Start a restored prefix and append a non-page-aligned suffix under deferred
   paged writes.
3. Verify hydration occurs before suffix append.
4. Verify module-contiguous suffix rows retain their computed values.
5. Verify the subsequent decode update does not rehydrate or replace them.
6. Verify derived top-k/gather state is invalidated at the rebase boundary.

### Static/focused gate

Run the smallest relevant suite first:

```bash
PYTHONPATH=. /home/remichu/miniconda3/envs/exl_glm/bin/python -m pytest -q \
  tests/test_host_page_store.py \
  tests/test_glm_decode_segment_graph.py
```

Also run `py_compile` on changed Python files and `git diff --check`.

Record these correctness checks in `GLM/experiment_result.md` as required by
the repository instructions.

## Runtime validation plan

All model serving and inference probes must run in detached `tmux` sessions
with logs under `/home/remichu/logs`.

### Gate A: repaired RAM-L2 path, outer graph off

Use the production model and current 256k RAM-L2 placement:

```text
model: /mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8
placement: GLM/glm5_2_placement_8gpu_3p1_q8_256k_l2.yaml
GPU cache: Q8, 256256 slots
host cache: 48 GiB
max chunk: 1024
batch/concurrency: 1
full prompt cache: on
partial prompt cache: off
F7 pipeline: on, graph off, segment sync on
outer decode segment graph: off
MTP: off
```

Use a substantive 35k+ Pi lineage, not `Say OK`. A minimal user-visible pair is:

1. Seed/continue the session with a normal response.
2. Ask a clearly unrelated follow-up such as explaining quicksort with an
   example.
3. Ask a second substantive follow-up about quicksort complexity or worst-case
   pivot behavior.

Require:

- the answer addresses the newest user prompt rather than an earlier branch;
- nonempty, coherent output on both follow-ups;
- no repeated reasoning tags, stale Herdr text, NUL, phrase loop, CUDA error,
  gather OOB, or immediate unexplained EOS;
- prompt tokens, cached tokens/pages, prefill tok/s, TTFT, decode tok/s, timed
  decode wall, `n_warm`, `n_meas`, and generated quality recorded;
- host admission reports whether the prefix came from GPU L1 or RAM L2;
- no pending restored-cache metadata remains after suffix prefill;
- first-step top-k overlap/bounded probability metrics against the matched
  GPU-L1 or cold control. Do not require exact full-logit equality under the
  accepted GLM drift policy.

### Gate B: outer graph compatibility

Only after Gate A passes, repeat the same cached continuation with exactly one
change:

```text
GLM_DECODE_SEGMENT_GRAPH=1
```

Do not sweep other flags. This is a diagnostic A/B required to repair the
fastest production path.

- If it passes twice in fresh processes with coherent substantive follow-ups,
  outer graph can remain a promotion candidate.
- If it fails while Gate A passes, stop and repair prompt-cache graph
  invalidation/rebase. Do not weaken the quality gate or blame accepted prefill
  nondeterminism for stale semantic output.

### Gate C: production promotion

After the fastest candidate passes:

1. Run the exact main Gallama configuration from a fresh process.
2. Complete at least two sequential substantive Pi turns above 32k.
3. Confirm both prefill and decode performance plus coherent generation.
4. Update `GLM/experiment_result.md` with the exact command, tmux/log names,
   commit, model, placement, GPU UUID order, cache sizes, flags, cache hits,
   throughput, timing, quality, conclusion, and rollback.
5. Commit the runtime fix/tests/docs before re-enabling the 48-GiB setting in
   the permanent main profile.

## Success definition

The issue is repaired only when this statement is supported by tests and logs:

> On the production 3.1bpw HQ8 MUL1 sparse stack above 32k, a restored GPU-L1
> or RAM-L2 full-page prefix is hydrated before F7 suffix prefill, the newest
> partial-page user suffix remains authoritative through first decode, and two
> consecutive substantive Pi follow-ups are coherent while both prefill and
> decode performance are reported.

A unit test alone is not promotion. A fresh-process single prompt is not a
follow-up gate. A speed result with stale, empty, repetitive, or unrelated text
is a failure.

## No-go and stop conditions

- Do not re-enable RAM L2 in the main profile after only the unit patch.
- Do not validate with outer graph on first; isolate the pipeline repair with
  the previously safe graph-off policy.
- Do not run a broad flag sweep. Use the one prescribed graph-off gate and one
  matched graph-on A/B.
- Do not enable partial prompt-cache reuse.
- Do not change quant, placement, chunk size, or sparse threshold to hide the
  lifecycle failure.
- Do not require exact generated-token identity across cold prefill samples;
  use coherent generation and bounded top-k/logit metrics.
- Do not overwrite unrelated dirty worktree changes.

## Code and repository state at handover

ExLlamaV3 repository:

```text
branch: glm5.2-mtp-allocator-fix
tip observed: ba208b8 fix(glm): rebalance 256k placement for RAM L2
RAM-L2 implementation: baae761 feat(glm): complete host cache phase 6
Gallama wiring documentation: 2e38070 docs(glm): record Gallama host cache wiring
```

Gallama repository:

```text
path: /home/remichu/work/ML/gallama
branch observed: mcp_tool_invocation
tip observed: be739f2 feat(exllamav3): expose host RAM KV cache
```

Both worktrees contained unrelated user changes. Inspect `git status` first,
stage only task-owned files, and follow the repository commit policy.

No new inference run, correctness test, source edit, or Gallama restart was
performed during the diagnosis that produced this handover. The findings came
from the saved Pi transcript, live process/config inspection, existing
experiment records, and code-path analysis.

## References

- `GLM/PROPOSAL_HOST_RAM_L2_PAGED_KV_CACHE_2026-07-14.md`
- `GLM/HANDOVER_DSA_PROMPT_CACHE_STATE_FIX_2026-07-11.md`
- `GLM/GALLAMA_PARTIAL_PROMPT_CACHE_CORRUPTION_2026-07-11.md`
- `GLM/experiment_result.md`
- `exllamav3/generator/pagetable.py`
- `exllamav3/generator/job.py`
- `exllamav3/model/model.py`
- `exllamav3/modules/mla.py`
- `tests/test_host_page_store.py`
- `tests/test_glm_decode_segment_graph.py`
