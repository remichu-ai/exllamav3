# F7 handover — GLM-5.2 real prefill pipeline overlap

**Date:** 2026-07-04
**Branch:** `glm5.2-phase1`
**Current head:** `ebdc7b6` (`F7 prefill pipeline + _latent_write_paged sync fix`)
**Purpose:** continue Phase 7 after the pinned-handoff prerequisite. The remaining target is the **real F7 win**: overlapping prompt-prefill chunks across layer-split GPU segments.

## 0. STATUS UPDATE 2026-07-04 23:30 — pipeline correct but GIL-blocked

The wavefront pipeline is **implemented, correct, and quality-gated**, but does
NOT yet produce prefill overlap. The blocking root cause was identified and
requires a different approach (per-segment prefill CUDA graphs).

**What landed (commit `ebdc7b6`):**
1. `model_segmented.py::prefill_segmented_pipeline()` — wavefront scheduler
   with per-segment CUDA streams, event deps, and threaded workers (one
   `threading.Thread` per segment).
2. `model.py::prefill_pipeline()` — wrapper: per-chunk `prepare_inputs` +
   dispatch.
3. `job.py::_try_prefill_pipeline()` — `GLM_PREFILL_PIPELINE=1` gated fast
   path collecting all remaining page-aligned chunks.
4. **`mla.py::_latent_write_paged` sync fix (DECODE WIN +11.5%, PROMOTED):**
   the per-page-boundary `int(bt[page_off].item())` was a
   `cudaStreamSynchronize` on every MLA layer per chunk AND per decode token.
   Fixed to read the CPU `params["block_table"]` (`.tolist()`, sync-free).
   Result: **decode 25.22 → 28.14 tok/s @16k** (quality-gated, unique=41
   identical). nsys `cudaStreamSynchronize` dropped 16× (10840→687 ms CPU).

**Why prefill overlap did NOT work (nsys-confirmed):**
- `sum(device busy) ≈ prefill wall` (26775 vs 26585 ms) — no GPU overlap.
- The sync fix removed the host-blocking syncs, but **Python's GIL prevents
  concurrent kernel launching across segment worker threads.** Each segment's
  `forward_ls` is a long Python loop (`module.forward`, `prepare_for_device`)
  holding the GIL; segment s+1's worker cannot launch kernels while segment
  s's worker is inside its loop.
- The event/stream/threading structure is CORRECT — it will work once the
  per-segment launch loop stops holding the GIL.

**Next step (the real F7 win): per-segment prefill CUDA graphs.**
Capture each segment's prefill TransformerBlock sequence as a CUDA graph
(like `_forward_ls_graphed` does for decode, but for the prefill shape:
seqlen > 1, b12x extend + gather prefill). Then per chunk, the host does one
`cudaGraphLaunch` per segment — graph launches CAN be overlapped across
segment streams from a single host thread (no GIL contention because there's
no Python kernel-launch loop per chunk). Prefill chunks are fixed-size
(= max_chunk), so one graph per segment suffices (re-capture only if chunk
shape changes).

Traces: `GLM/logs/nsys_f7_pipeline_16k_v3.{nsys-rep,sqlite}`
Full experiment log: `GLM/experiment_result.md` entry
"2026-07-04 23:30 +08 — F7 prefill pipeline: GIL-blocked, but sync fix gives decode win".

---

## 1. Read first

Before implementing, read:

- `AGENTS.md` — especially GLM experiment logging, fast-iterate benchmark, quality gate, and commit policy.
- `GLM/Fable_handover.md` — sections `0b`, `F7`, and `F9` for the nsys evidence and current roadmap.
- `GLM/experiment_result.md` — entries:
  - `2026-07-04 21:10 +08 — F7 phase 1: pinned async LS prefill segment handoff`
  - `2026-07-04 21:45 +08 — F7 nsys after pinned handoff: still serialized`
  - `2026-07-04 22:05 +08 — F7 side probe: pinned get_for_device CPU→GPU copies not useful`

---

## 2. Current baseline and goal

Current quality-gated fast-iterate target at 16k:

```text
prefill: 599.2 tok/s, TTFT 27.3s
decode:  25.22 tok/s
gen:     coherent, unique=41 max_run=1
```

Fast-iterate command is in `AGENTS.md`. Use 16k unless doing a quick smoke. Always record **both prefill and decode** plus `gen:` quality.

Real F7 goal:

- Turn prefill from serialized segment execution into wavefront / pipeline execution.
- nsys success condition:

```text
Before: sum(device busy) ~= prefill wall
After:  sum(device busy) >> prefill wall, with 2+ GPUs busy for a meaningful fraction
```

Expected realistic gain after real overlap: roughly **2–2.5× TTFT improvement** if sync/copy blockers are removed. Do not promote small 600–615 tok/s fluctuations as F7 wins.

---

## 3. What was already done

### 3.1 Commit `33d229c` — pinned prefill segment handoff prerequisite

Touched:

- `exllamav3/model/model_ls.py`
- `exllamav3/model/model_segmented.py`

Added:

- `ModelLSMixin._forward_ls_transfer_hidden(x, dev, env_var=...)`
- `ModelSegmentedMixin._ls_segment_input_device(...)`
- `ModelSegmentedMixin._transfer_to_ls_segment(...)`
- `prefill_segmented()` pre-transfers hidden state into the target LS segment with:

```text
GLM_PREFILL_SEGMENT_PINNED_XFER=1
```

This reuses the decode pinned staging path for non-P2P inter-segment hidden-state transfers. It is correct/coherent on full model, but it does **not** create meaningful overlap by itself.

### 3.2 Validation from commit `33d229c`

Full 16k fast run log:

```text
~/logs/f7-prefill-fast.log
```

Result:

```text
prefill = 603.8 tok/s, TTFT = 27134 ms
decode  = 25.54 tok/s
gen     = tokens=51 unique=41 max_run=1 coherent
```

This is in the noise band vs 599.2 baseline; not promoted.

### 3.3 nsys after pinned handoff — still serialized

Trace files:

```text
GLM/logs/nsys_f7_pinned_16k.nsys-rep
GLM/logs/nsys_f7_pinned_16k.sqlite
~/logs/f7-nsys-16k.log
```

Analyzer command:

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/analyze_nsys_sqlite.py GLM/logs/nsys_f7_pinned_16k.sqlite
```

Key nsys result:

```text
prefill wall = 26729.7 ms
cuda:0 busy = 6506.5 ms
cuda:1 busy = 7895.3 ms
cuda:2 busy = 2572.4 ms
cuda:3 busy = 6352.9 ms
cuda:4 busy = 3300.5 ms
sum busy    = 26627.7 ms
```

Conclusion: still effectively serialized. Existing chunk loop did not enqueue ahead.

CPU API still dominated by:

```text
cudaStreamSynchronize = 10840 ms
cudaMemcpyAsync       = 9332 ms
cudaLaunchKernel      = 2954 ms / 467k launches
```

### 3.4 Side probe reverted — pinned `get_for_device()`

Temporary local change to `exllamav3/util/tensor.py::get_for_device()` pinned CPU tensors and used nonblocking CPU→CUDA copies under `EXL3_PINNED_GET_FOR_DEVICE=1`.

Log:

```text
~/logs/f7-pinned-getdev-fast.log
```

Result:

```text
prefill = 602.7 tok/s, TTFT = 27183 ms
decode  = 25.72 tok/s
gen     = coherent
```

No real prefill improvement. The change was reverted and not committed.

---

## 4. Why pinned handoff did not solve F7

The old/current execution model is still logically:

```text
chunk0: seg0 -> seg1 -> seg2 -> seg3
chunk1: seg0 -> seg1 -> seg2 -> seg3
chunk2: seg0 -> seg1 -> seg2 -> seg3
...
```

The pinned transfer helper only improves how `x` moves at a boundary. It does not make segment 0 start chunk `i+1` while segment 1 runs chunk `i`.

Real F7 needs wavefront execution:

```text
time 0: seg0 chunk0
time 1: seg0 chunk1   + seg1 chunk0
time 2: seg0 chunk2   + seg1 chunk1   + seg2 chunk0
time 3: seg0 chunk3   + seg1 chunk2   + seg2 chunk1   + seg3 chunk0
...
```

---

## 5. Recommended implementation scope

Keep the first real pipeline prototype narrow and gated:

```text
GLM_PREFILL_PIPELINE=1
```

Initial supported scope:

- GLM only
- batch size 1
- one active prefill sequence
- segmented LS model only
- no recurrent cache
- no draft/MTP
- no multimodal atomic prefill
- page-aligned chunks only
- `max_chunk=2048` first, then test `1024/512` only if needed
- exact placement `GLM/glm5_2_placement_5gpu.yaml`

If any unsupported condition is detected, fall back to the existing sequential `prefill_segmented()` path.

---

## 6. Core design: explicit segmented prefill wavefront

### 6.1 Factor a per-segment primitive

Current path:

```python
model.prefill(input_ids, params)
  -> prepare_inputs
  -> prefill_segmented(x, params)
```

Needed primitive inside `ModelSegmentedMixin` or a small GLM-specific helper:

```python
run_prefill_segment(seg_idx, x_or_ids, params_for_chunk) -> hidden_or_none
```

Behavior:

- non-final LS segments:
  - transfer input to segment input device if needed
  - run `forward_ls(x, params, fwd_modules=seg.fwd_modules)`
  - return hidden state for next segment
- final LS segment:
  - transfer input to final segment input device if needed
  - run `prefill_ls(x, params, fwd_modules=seg.fwd_modules)`
  - writes KV/cache/indexer state
  - returns `None`

Important: each chunk needs an independent `params` dict. Do **not** share mutable `params` across in-flight chunks because `dev_cache`, `layer_instance`, `prefill`, and cache-related fields are mutated during forward.

### 6.2 Per-segment streams

Create one stream per LS segment/device:

```python
segment_streams = [torch.cuda.Stream(device=seg_device) for seg in ls_segments]
```

Same segment must process chunks in order on its own stream. That preserves per-layer KV/cache append order.

### 6.3 Event dependencies

For stage `(segment s, chunk c)`:

- If `s > 0`, wait on `done[s - 1][c]`.
- Transfer hidden state from previous segment to current segment asynchronously.
- Run the segment.
- Record `done[s][c]` on the segment stream.

Pseudo-code shape:

```python
for wave in range(num_chunks + num_segments - 1):
    for s in reversed(range(num_segments)):
        c = wave - s
        if c < 0 or c >= num_chunks:
            continue

        stream = segment_streams[s]
        with torch.cuda.device(seg_device[s]), torch.cuda.stream(stream):
            if s == 0:
                x = prepared_inputs[c]
            else:
                stream.wait_event(done[s - 1][c])
                x = transfer_hidden(boundary_hidden[s - 1][c], seg_device[s])

            out = run_prefill_segment(s, x, params_for_chunk[c])
            if s + 1 < num_segments:
                boundary_hidden[s][c] = out
            done[s][c].record(stream)
```

After scheduling all waves, wait only for the final segment's last event before returning to generator bookkeeping.

### 6.4 Hidden-state buffer/ring

Hidden state size at chunk 2048 is roughly:

```text
[1, 2048, hidden_size] bf16 ~= 25 MB
```

Avoid retaining every boundary tensor if possible. Use a ring of buffers per boundary:

```text
boundary 0->1: slots = pipeline_depth or num_segments + 1
boundary 1->2: slots = pipeline_depth or num_segments + 1
boundary 2->3: slots = pipeline_depth or num_segments + 1
```

The current `_forward_ls_transfer_hidden()` already has pinned staging slots keyed by `(src, dst, shape, dtype)`, but the real scheduler may need explicit ownership/lifetime so a slot is not overwritten before the next segment consumes it.

Start simple: retain `boundary_hidden[s][c]` tensors for all chunks for correctness, then optimize memory with rings once the wavefront works. At 16k / chunk 2048 there are only 8 chunks, so retained hidden tensors are tolerable for prototype.

---

## 7. Where to integrate

Likely files:

- `exllamav3/model/model_segmented.py`
  - add/factor segment primitive and wavefront scheduler
- `exllamav3/model/model_ls.py`
  - keep using `_forward_ls_transfer_hidden()`
- `exllamav3/generator/job.py`
  - current prefill chunk loop calls `self.generator.model.prefill(...)` once per chunk
  - either add a model method that can accept multiple chunks, or add a narrow GLM fast path in job prefill that submits all uncached chunks at once

Lowest-risk integration path:

1. Keep existing `Job.prefill()` sequential behavior by default.
2. Add a gated fast path when all conditions match:

```python
if os.environ.get("GLM_PREFILL_PIPELINE") == "1" and can_pipeline_this_job:
    return self._prefill_pipeline_single_sequence(...)
```

3. The fast path should gather all remaining prompt chunks, build per-chunk `params`, and call a new model method such as:

```python
model.prefill_segmented_pipeline(chunk_input_ids, chunk_params_list)
```

This avoids trying to pipeline through the existing one-chunk-at-a-time generator loop.

---

## 8. Params and cache details to preserve

For each chunk, preserve the existing semantics from `exllamav3/generator/job.py` around lines ~1084 onward:

```python
params = {
    "attn_mode": "flash_attn",
    "block_table": seq.block_index_tensor,
    "cache": self.generator.cache,
    "cache_seqlens": torch.tensor([prefill_start], dtype=torch.int32),
    "recurrent_states": ...,
    "indexed_embeddings": self.embeddings,
    "inv_freq": self.alt_rope_freqs,
}
apply_minimax_m3_env_params(params)
```

For the first prototype, reject/fallback when:

- recurrent state is not `None`
- `self.embeddings` / multimodal atomic prefill is active
- draft model / MTP / dflash is active
- partial page reuse changes `prefill_start` mid-path in a way that complicates chunk collection

Each chunk's `cache_seqlens` must equal that chunk's logical start position. This is critical for KV/cache writes and DSA indexer state.

Do not share `params["dev_cache"]` across chunks.

---

## 9. Validation gates

### 9.1 Syntax

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python -m py_compile \
  exllamav3/model/model_ls.py \
  exllamav3/model/model_segmented.py \
  exllamav3/generator/job.py
```

### 9.2 Mini correctness / smoke

Use a single-GPU mini run first if changes affect cache writes or chunk semantics. Note: the existing b12x-vs-torch gate currently reports only 50% exact token match while both outputs are non-degenerate; this predates F7 and should not be treated as proof the pipeline broke unless it worsens. Still check coherence.

Existing gate command shape:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/test_b12x_extend_correctness.py --max_chunk 1024
```

### 9.3 Full fast-iterate benchmark

Use AGENTS.md fast-iterate command, adding:

```text
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_SEGMENT_PINNED_XFER=1
```

Required output to log:

- prefill tok/s and TTFT
- decode tok/s
- prompt length / max_chunk / cache size
- GPU/device env and placement
- `gen:` line, especially `unique` and `max_run`

### 9.4 nsys proof

If benchmark improves, run nsys and analyze. Use the same pattern as:

```bash
/usr/local/cuda-13.2/bin/nsys profile \
  -t cuda,nvtx -s none --cpuctxsw=none \
  -c cudaProfilerApi --capture-range-end=stop \
  --cuda-graph-trace=node \
  -o GLM/logs/nsys_f7_pipeline_16k \
  <env...> /home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_nsys_profile.py \
    --length 16384 --n_warm 1 --n_meas 4 --warm_new_tokens 4 \
    --max_chunk 2048 --reserve 16,16,5,2,2 \
    --placement_yaml GLM/glm5_2_placement_5gpu.yaml --sparse
```

Export/analyze:

```bash
/usr/local/cuda-13.2/bin/nsys export --type sqlite --output GLM/logs/nsys_f7_pipeline_16k.sqlite GLM/logs/nsys_f7_pipeline_16k.nsys-rep
/home/remichu/miniconda3/envs/exl_glm/bin/python GLM/analyze_nsys_sqlite.py GLM/logs/nsys_f7_pipeline_16k.sqlite
```

Promotion requires both speed + nsys overlap, not just a noisy tok/s bump.

---

## 10. Known pitfalls

1. **Shared mutable params**
   - `params` is mutated by layer execution. Use separate dicts per chunk.

2. **Default stream accidental serialization**
   - If all segment work happens on default streams with implicit syncs, wavefront may not overlap.
   - Use explicit per-device streams and event waits.

3. **Tensor lifetime**
   - A hidden tensor cannot be freed/reused before the next segment has consumed it.
   - Start by retaining per-chunk boundary tensors; optimize later.

4. **Cache write order**
   - Same segment must process chunks in increasing chunk order.
   - The final segment must write cache for chunk 0 before chunk 1, etc.

5. **Non-P2P host bounce**
   - 5090/4090/3090 links may lack P2P. Use `_forward_ls_transfer_hidden()` or explicit pinned staging.

6. **Stream sync sources**
   - nsys showed huge `cudaStreamSynchronize`. If wavefront still serializes, inspect where these calls originate.
   - Do not add new `.item()` or `torch.cuda.synchronize()` in the hot path.

7. **Quality gate**
   - A speed number without coherent `gen:` does not count.
   - The old positions bug produced fast but corrupt numbers; always check generation.

---

## 11. Do not spend time here yet

- Do not work on placement/EP until the final 3090 lands and user asks.
- Do not promote F9 as F7; F9 is useful but separate.
- Do not revive F3 current attention variant for this task.
- Do not chase pinned `get_for_device()` again unless nsys proves it matters; one probe already showed no prefill gain.

---

## 12. Minimal next step for the next agent

1. Add `GLM_PREFILL_PIPELINE=1` gated prototype.
2. Build all remaining prompt chunks for the single active job.
3. Add `model.prefill_segmented_pipeline(chunks, params_list)` using per-segment streams/events.
4. Run 16k fast-iterate and inspect `gen:`.
5. If speed improves, run nsys and confirm multi-GPU prefill overlap.
6. Log every run in `GLM/experiment_result.md` and commit completed changes.
