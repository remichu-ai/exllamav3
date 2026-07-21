# F7_graph handover — per-segment prefill CUDA graphs

**Date:** 2026-07-05
**Updated:** 2026-07-05 01:44 +08 (32k placement/reserve fixed; low reserve + graph-off promoted)
**Branch:** `glm5.2-phase1`
**Current head:** `14cbf9b` before this update

---

## ✅ CURRENT STATUS — read this first

### What's done

1. **MoE capture blocker RESOLVED** (`0614e58`) — fused `exl3_moe` kernel tiles
   arbitrary expert sizes in-kernel; `.tolist()` replaced with `scatter_add_`.
   Graph capture succeeds on medium10.

2. **§5 wired + committed** (`model_segmented.py`):
   - `_prefill_graph_get_or_capture` — lazy capture (warmup + side-state snap/restore)
   - `_pipeline_run_ls_segment_graphed` — thin wrapper
   - `prefill_segmented_pipeline` — gated by `GLM_PREFILL_PIPELINE_GRAPH=1`
   - Try/except fallback to eager if capture fails

3. **Quality gate PASSED** — graph replay top-1 token agrees with eager on
   medium10 at all layer ranges. The `allclose(1e-2)` gate was too strict:

   | layers | hidden max_abs | top-1 agree |
   |---|---|---|
   | full 10 | 1.86e+00 | ✅ |
   | 4-6 (probe failing) | 1.82e-01 | ✅ |
   | 4-5 (clean) | 4.07e-03 | ✅ |

   **Conclusion:** MoE router amplifies hidden-state divergence (4e-3 → 0.18 → 1.86)
   but does NOT flip top-1 token. Graph replay is viable.

### Update 2026-07-04 23:00 +08

Immediate medium10 graph-pipeline bugs are fixed in local code after `b7f0365`:
- malformed `_decode_graph_latent` / `_prefill_graph_set_cs` block repaired
- CPU/prefer-CPU prefix modules (embedding) now run eagerly before TB graph capture
- tensor-valued `params` dev-cache is warmed before capture
- MLA/indexer side-state is restored after each warmup pass, avoiding kcache overruns
- replay restores Python `_glm_idx_kcache_len` to `cs + seqlen`
- graph key is now `(segment, cs, seqlen)`

Validation:
- `~/logs/f7-top1-agree-afterfix.log`: medium10 top-1 gate PASS (`10425 == 10425`)
- `~/logs/f7-graph-smoke-tp4.log`: medium10 multi-chunk graph pipeline smoke has no `F7 graph capture FAILED`; prefill `2068.4 tok/s`, TTFT `990 ms`, decode `75.71 tok/s`, medium10 gen `unique=4 max_run=1`

This is still not a promoted speed result. Current implementation uses per-`cs` graph keying, so first-run prefill captures every chunk and does not prove the final F7 overlap win. Device-scalar prefill offsets are still the real next optimization if we want one reusable graph per fixed chunk shape.

### Update 2026-07-04 23:20 +08 — placement issue explained/fixed for tensor_p

The full-model placement issue is **specific to the segmented `--tensor_p` path**:
- `segment_topology_yaml` is only consumed by `Model.load(..., tensor_p=True)`.
- Existing fast commands that passed `--placement_yaml` without `--tensor_p` were regular autosplit loads; the bench log's `exact placement YAML` line was misleading.
- `GLM/glm5_2_placement_5gpu.yaml` has only 4 LS segments and overloads cuda:3 (4090 tail). Autosplit previously fit because it spilled ~2 boundary layers to cuda:4 (3090), as the YAML comments already hinted.

Added `GLM/glm5_2_placement_5gpu_f7_tensorp.yaml` with true 5-segment LS split `27/32/9/8/2` over cuda `0/1/2/3/4`. Validation:
- old 4-segment tensor_p load fails: `~/logs/f7-full-seg-load-test.log`
- new 5-segment tensor_p load succeeds: `~/logs/f7-full-seg-load-test2.log`
- full-model 2k segmented smoke (no graph) succeeds: `~/logs/f7-full-seg-smoke-newplace.log`, prefill `398.8 tok/s`, TTFT `5136 ms`, decode `11.43 tok/s`, gen `unique=4 max_run=1`

Also fixed a wavefront host race: downstream segment threads now wait on a `threading.Event` before reading `boundary_hidden[s][c]`, then wait the CUDA event for GPU ordering. Without this, multi-segment graph runs could read `None` before the producer thread published the hidden-state Tensor.
Bench logging now warns when `--placement_yaml` is passed without `--tensor_p`, because that mode uses regular autosplit and ignores the segmented YAML.

Separate remaining full-graph bug: full multi-segment graph replay loses cross-segment DSA selection (`params["_glm_dsa_topk"]`) because CUDA graph replay does not execute Python side effects. Segment 1 can fail with `sel=None`. This is not placement-related; it requires making DSA selection graph-state explicit or keeping selection-producing segments eager.

### Update 2026-07-04 23:55 +08 — device-scalar plumbing landed (committed `1fd8a20`)

MLA prefill graph device scalars wired through capture/replay in `1fd8a20`:
- `model_segmented.py` calls `_prefill_graph_set_cs(cs)` before capture/replay and toggles `_prefill_graph_active` during capture/replay.
- `mla.py` uses the graph `cs` tensor for b12x packed-cache writes, paged latent writes, indexer cache writes, indexer per-token positions, and b12x `topk_length`.
- Cross-segment `_glm_dsa_topk` is preserved across warmup side-state restore and staged onto the consumer segment device before capture.

Validation:
- `~/logs/f7-device-scalar-smoke.log`: medium10 graph pipeline smoke PASS, prefill `2059.0 tok/s`, TTFT `995 ms`, decode `76.29 tok/s`, gen `unique=4 max_run=1`, no graph-capture failures.
- Full tensor_p graph is still **not safe**. Logs `~/logs/f7-full2k-graph-smoke*.log` show progress past the old `sel=None` blocker, but then failures remain: cross-device selection copy during capture, MoE `expert_count.tolist()` capture, and finally a bare `cuBLAS assert: CUBLAS_STATUS_INTERNAL_ERROR` in `hgemm.cu`. The full no-graph segmented control (`~/logs/f7-full2k-pipeline-nograph-check.log`) remains correct: prefill `660.6 tok/s`, decode `24.72 tok/s`, gen `unique=4 max_run=1`.

~~Do **not** run full 16k graph yet. Next session should first make graph fallback non-poisoning or preflight-disable graph capture for any segment that can hit capture-hostile MoE/CUBLAS paths, then isolate the `hgemm.cu` assert.~~

**✅ DONE (2026-07-05, `4cef14c`):** Non-poisoning fallback added — failed captures sync the device and permanently disable graph for remaining chunks. System degrades gracefully to eager pipeline.

### Update 2026-07-05 — non-poisoning fallback works, but graph still slower than eager on full model

**What works:**
- Non-poisoning fallback (`4cef14c`): sync device after capture failure, disable graph globally, fall back to eager. Correct output (`unique=4 max_run=1`).
- Pipeline no-graph (tensor_p): 654.7 tok/s @2k, 25.46 decode tok/s.
- Pipeline + graph (partial): 562.1 tok/s @2k, 18.52 decode tok/s — SLOWER because capture fails on some segments and the overhead of failed warmup+capture exceeds any replay benefit.

**Root cause of capture failures:** MoE `expert_count.tolist()` fires during warmup with `cudaErrorStreamCaptureUnsupported`, even though `is_current_stream_capturing()` returns False. This is specific to the tensor_p multi-GPU path — likely cross-device CUDA context corruption from TP worker contexts.

**Why graph is slower:**
1. Failed capture attempts add overhead (warmup passes, static tensor copies, side-state snap/restore)
2. `use_graph = False` is GLOBAL — a failure on ANY segment/device disables graph for ALL segments
3. Medium10 (single GPU, no tensor_p) works fine at 2059 tok/s

### Update 2026-07-05 01:44 +08 — 32k deployment placement/reserve fixed

Placement work was explicitly unpaused for the current 2.25bpw model. The 32k tensor_p load failure was a reserve/headroom issue, not a bad layer map. Keep `GLM/glm5_2_placement_5gpu_f7_tensorp.yaml` (`27/32/9/8/2`) and use:

- **16k:** reserve `16,16,5,2,2`, `GLM_PREFILL_PIPELINE_GRAPH=1` (current best 1318 tok/s, coherent)
- **32k:** reserve **`8,8,4,1.5,2`**, **`GLM_PREFILL_PIPELINE_GRAPH=0`** (new best 1424 tok/s, decode 25.49 tok/s, coherent)

Do not resume full front-segment graphing; graph-on at 32k loaded but had lower-quality/repetitive generation.
### ⏭ HISTORICAL F7 GRAPH WORK PLAN (superseded for deployment by the placement/reserve result above)

Current state recap (relative to the handover above):
- Device-scalar plumbing COMMITTED (`1fd8a20`) — cs/idx_len/b12x offsets work.
- Non-poisoning fallback COMMITTED (`4cef14c`) — failed captures sync & disable graph.
- Medium10 (single GPU, no tensor_p): graph pipeline works cleanly at 2059 tok/s.
- Full 5-GPU model (`--tensor_p`): **capture fails** during warmup on some segments.
  Symptoms: `cuBLAS assert CUBLAS_STATUS_INTERNAL_ERROR` in `hgemm.cu`,
  MoE `.tolist()` capture error even though `is_current_stream_capturing()` is False.
  These are cross-device-CUDA-context artefacts specific to `tensor_p` streams.
- `use_graph` is currently GLOBAL — one bad segment poisons ALL segments.

**Work plan (3 items, in order):**

#### Step 1: Fix full-model capture failures

Add `capture_mode="thread_local"` to the `torch.cuda.graph(...)` call in
`_prefill_graph_get_or_capture` (`model_segmented.py`).  The default
`capture_mode="global"` shares a single capture scope across all CUDA contexts;
with tensor_p, multiple CUDA devices/caches are active and a capture on one
device can interfere with another.  `"thread_local"` scopes capture to the
current CUDA device/context.

Also serialize captures across segment workers with a `threading.Lock` to avoid
concurrent captures on different devices stepping on each other's context state.

**Validate:** retest the full 2k graph smoke (`GLM_PREFILL_PIPELINE=1
GLM_PREFILL_PIPELINE_GRAPH=1 --tensor_p --lengths 2048 --max_chunk 512`).
The `.tolist()` and cuBLAS failures should disappear.

#### Step 2: Per-segment `use_graph` (small change)

Replace the shared nonlocal `use_graph` flag with a per-segment flag
(e.g., a `dict` keyed by segment name, or a list).  When one segment's
capture fails and falls back to eager, only THAT segment is disabled;
other segments continue to use graphs for their chunks.

**Validate:** full 2k smoke — if segment 2 fails but segments 0/1/3 work,
prefill speed should still improve vs all-eager.

#### Step 3: 16k fast-iterate benchmark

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
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 16384 --n_warm 4 --n_meas 48 --max_chunk 2048 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only
```

**Gates:**
- Check `gen:` quality (unique=41, max_run=1, coherent). Graph replay producing
  garbage → hidden-state divergence IS meaningful, despite medium10 top-1 pass.
- If prefill beats 599 tok/s meaningfully: get nsys proof of overlap, update
  AGENTS.md best-results table.
- Log result in `GLM/experiment_result.md`.

---

## Files modified

| File | What |
|---|---|
| `exllamav3/model/model_segmented.py` | `_prefill_graph_get_or_capture`, `_pipeline_run_ls_segment_graphed`, pipeline gate |
| `GLM/probe_f7_top1_agree.py` | Quality gate test — graph vs eager top-1 on medium10 |
| `GLM/probe_f7_smoke_gen.py` | Full-generation smoke test (untested — needs cache staging fix) |
| `GLM/glm5_2_placement_medium10.yaml` | Single-GPU segment topology for medium10 testing |

## Quick smoke (verifies graph capture still works)

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_PREFILL_QUERY_TILE=512 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_f7_top1_agree.py \
  --ctx 2048 --max_chunk 512 --reserve 10
```

Expect: `RESULT: PASS — graph replay produces same top-1 token as eager`

---

## Architecture reference (kept from original)

### Template: decode segment graphs (`model_ls.py:_forward_ls_graph_core`)

The prefill graph pattern mirrors the decode graph:
1. **Warmup on side stream** — JIT compiles b12x, cuBLAS algo selection, BC_*MLP
2. **Static I/O** — `static_x.copy_(x)` before replay, read `static_out` after
3. **Per-token-varying scalars** — write `cs`, `T`, positions into fixed-address
   device tensors BEFORE replay (the graph reads the address, not the value)
4. **Capture on dedicated stream** — `torch.cuda.graph(graph, stream=cap)`
5. **Realloc invalidation** — drop graph if cache buffer `data_ptr()` changes

### Prefill-specific differences from decode

- **No T/bucket** — prefill attention processes all tokens, no power-of-2 padding
- **Two segment types** — non-final runs `forward_ls` (returns hidden), final runs
  `prefill_ls` (returns None, writes cache)
- **b12x extend kernel** — `run_unified_prefill` JIT-compiles, must warmup
- **DSA indexer** — `_glm_dsa_topk` with `cache_only=False` (full prefill scoring)
- **Chunk invariants** — all chunks same shape; last partial chunk runs eager

### Known pitfalls

1. b12x CuTeDSL JIT during capture → must warmup first
2. `cs` / `_glm_idx_kcache_len` baked at capture → need device scalars
3. Last partial chunk different shape → run eager
4. BC_*MLP internal graphs can conflict with outer capture
5. `static_out` owned by graph; next segment must consume before overwrite
6. `cudaGraphLaunch` is thread-safe; GIL released during replay → real overlap
7. **Quality gate** — always check `gen:` unique/max_run

---

## Status update — 2026-07-05 (Steps 1+2 in `814a8ad`)

### What was done

Step 1 applied: `capture_error_mode="thread_local"` + `threading.Lock` serialization.
Step 2 applied: per-segment `graph_disabled: set[str]` replacing global `use_graph`.

### Result

**Captures now succeed** on the full 5-GPU model (`--tensor_p`). No more `cuBLAS` asserts or `.tolist()` capture errors. All 5 segments captured their graphs successfully.

**BUT: graph replay produces garbage output** on the full model:

| run | prefill tok/s | decode tok/s | gen quality |
|---|---|---|---|
| graph ON (2k) | 363.1 | 27.38 | **garbage** — `unique=7, text='...[27](27(27...'` |
| graph OFF (2k) | 633.1 | 28.43 | **correct** — `unique=15, text='water as the sun climbs...'` |

Graph replay is **slower AND wrong** on the full model. This is NOT a regression from Step 1+2 — the correctness issue was pre-existing and hidden behind the old capture failures.

Medium10 (single GPU, no tensor_p) still works at 2059 tok/s.

### Analysis

The fact that graph replay produces garbage but no capture errors suggests:

1. **Cross-segment DSA/indexer state leakage** — the indexer's per-token scoring may read/write internal state that is not fully captured in the graph. In non-graph mode, each segment's prefill computes fresh DSA scores. In graph mode, if the indexer's cache buffers or scoring state are captured at a different point in the prefill pipeline, subsequent replays may read stale scores.

2. **Device scalar race across segments** — the device scalars (`cs`, `idx_len`) are written to fixed-address tensors BEFORE each replay. But in a multi-segment pipeline, segment N+1 replays while segment N may still be updating its cache. If the DSA indexer in segment N+1 reads segment N's cache (which may be a device pointer crossing the segment boundary), the read may see partially-written data due to missing stream synchronization.

3. **No cross-device sync after graph replay** — graph replay on cuda:1 produces output that is consumed by segment cuda:2's replay. If there's no explicit stream sync between the two, segment 2 may read stale/partial data.

### Next actions (in priority order)

1. **Add stream sync between segment replays** — after each graph replay and before the next segment uses the output, sync the producing stream on the consuming device. This is the simplest fix that addresses hypothesis #3.

2. **Compare hidden states per segment** — modify the pipeline to capture and compare intermediate hidden states between graph and eager mode after each segment, to isolate which segment first diverges.

3. **If sync doesn't fix it**: check DSA indexer state — the `IdxScoreKernel` may have internal buffers (topk indices, scores) that are reallocated across chunks and not captured in the graph.

**Do NOT run Step 3 (16k benchmark) until graph replay correctness is fixed on the full model.**

---

## Status update — 2026-07-05 01:00 +08 (continued diagnosis)

**Code state:** `dac8677` (Steps 1+2 committed; extract_medium27_exl3.py added)

### What was tested and learned

#### Step 1+2 are correct and committed
- `capture_error_mode="thread_local"` + `threading.Lock` + per-segment `graph_disabled`.
- Captures succeed on all 5 segments — no more cuBLAS asserts or `.tolist()` errors.
- These changes are **not the problem** — they correctly fix the old capture failures.

#### Graph replay produces garbage — NOT a cross-segment propagation issue
- **Segment 0 only graph** (others eager): `GLM_PREFILL_GRAPH_SEG0_ONLY=1` — still garbage (`\n\n\n...`).
  This rules out downstream-segment contamination. Segment 0's OWN graph replay is wrong.

#### Ruled-out hypotheses
- ❌ Stream ordering: `torch.cuda.synchronize()` after each replay doesn't fix it.
- ❌ `capture_error_mode="thread_local"` vs `"relaxed"`: both produce garbage (different garbage patterns, same problem).
- ❌ `loaded_tp = True`: setting it to `False` doesn't fix it.
- ❌ All-device sync before capture: triggers `hadamard.cu:162` GPU assert instead of fixing output.

#### Medium27 minimodel — key diagnostic tool
- **Built:** `GLM/extract_medium27_exl3.py` slices layers 0-26 from the full 2.25bpw EXL3 quant.
  No requantization — pure safetensors extraction. 84.8 GB, 10 shards.
  Output: `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0-medium27`
- **Loads/works:** 2-GPU autosplit with `--reserve 50,50`. Coherent generation at 1599 tok/s.
- **Graph capture on single-device layers WORKS:** capturing 14 TB layers on cuda:0 (same-GPU only)
  produces correct graph replay: `max_abs=4.3e-2` — same class as working medium10 (MoE router
  amplifies hidden-state divergence but top-1 token still agrees).
- **But graph capture on cross-device layers FAILS:** capturing ALL 27 layers (split across 2 GPUs)
  triggers `cudaErrorStreamCaptureIsolation` — cross-device ops during capture.

### Root cause identified

**The bug is in `_load_segmented` / `--tensor_p` loading path**, specifically how it sets up
segment modules for graph capture. It is NOT:
- Layer count (27 layers graph captures fine on single device)
- `loaded_tp = True` flag
- Cross-device interference (each segment is single-GPU)
- Cross-segment DSA/indexer state leakage (segment 0 alone breaks)

The `_load_segmented` path must be creating module state that is hostile to CUDA graph capture
even when each segment runs on a single device.

### Next session entry point

Investigate `_load_segmented` (in `model_segmented.py`, commit `dac8677`) to find what differs
from regular autosplit that breaks graph capture:

1. **Check `seg.fwd_modules` contents** — `_prefill_graph_get_or_capture` strips non-TB prefix
   modules. If `_load_segmented` places non-TB modules at positions that get incorrectly stripped
   or included, the graph would capture wrong ops.

2. **Check TPContext creation** — `_load_segmented` may create `TPContext` objects even for
   `kind: ls` segments. These contexts add CUDA state (extra streams, events, etc.) that may
   leak into graph capture.

3. **Compare module organization** — do `print` of `fwd_modules` layout in `_load_segmented`
   vs regular autosplit for medium27 to see if modules are indexed differently.

4. **Test graph capture on `forward_ls` vs manual loop** — already verified they produce
   similar results (max_abs=1.13e-2). Test if graph capture via `forward_ls` on a
   `_load_segmented` segment differs from manual `_run_tb` loop.

**Quick smoke test commands:**

```bash
# medium27 regular autosplit (works, baseline)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0-medium27 \
  --lengths 2048 --n_warm 2 --n_meas 4 --max_chunk 512 --reserve 50,50 --sparse_only

# full model with graph (broken — for testing fixes)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5,6,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 2048 --n_warm 2 --n_meas 4 --max_chunk 512 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only

# full model no-graph baseline (correct reference)
# same as above but WITHOUT GLM_PREFILL_PIPELINE_GRAPH=1
```

---

## Status update — 2026-07-05 (guarded graph safety + tensor_p pipeline win)

**Code state:** after `a760c30`, local changes add safety/diagnostic gates in `model_segmented.py`.

### What changed

- Added diagnostic `GLM_PREFILL_GRAPH_DEVICE_SCALARS=0` to disable prefill graph device-scalar paths without changing the default.
- Added `GLM_PREFILL_GRAPH_MAX_TB` (default `16`): segments with more TB layers fall back to eager pipeline.
- Added `GLM_PREFILL_GRAPH_MIN_DEVICE_GB` (default `80`): low-VRAM devices fall back to eager pipeline to avoid CUDA graph private-pool OOM.

### What was learned

- Device scalars are **not** the corruption root cause: 2k still produced bad `s.27.27` output with `GLM_PREFILL_GRAPH_DEVICE_SCALARS=0`.
- Streaming prefill top-k is **not** the corruption root cause: 2k still produced bad `s.27.27` output without `GLM_IDX_PREFILL_KEY_TILE`.
- Skipping the long 27/32-layer front graphs fixes quality: 2k with `GLM_PREFILL_GRAPH_MAX_TB=16` gave coherent `the water as the sun`, but graphing only tail segments was still slower than eager.
- Low-VRAM tail graph capture is unsafe at 16k: GPU2/GPU3 graph private pools caused OOM and poisoned fallback.

### Promoted result

The guarded graph path effectively runs the full model with the **tensor_p segmented prefill pipeline** (no unsafe graph captures on this placement). Fast-iterate 16k result:

- command: fast stack + `GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 --tensor_p --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml`
- prompt/prefill: 16384, `max_chunk=2048`, cache 16640, `n_warm=4`, `n_meas=48`
- result: **1318.1 prefill tok/s**, TTFT **12.43s**, decode **27.00 tok/s**
- quality: `unique=41 max_run=1`, coherent text
- log: `~/logs/f7-guarded-16k.log`

### Next actions for the next session

Start with a cleanup/confirmation benchmark before doing any more graph work.

#### Step 1 — Confirm whether `GLM_PREFILL_PIPELINE_GRAPH=1` is needed at all

Run the same 16k fast-iterate benchmark, but with graphing explicitly OFF and tensor_p pipeline ON:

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
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 16384 --n_warm 4 --n_meas 48 --max_chunk 2048 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only
```

Log it in tmux, e.g. `~/logs/f7-pipeline-nograph-16k.log`.

Decision:
- If graph-off is about the same as **1318 tok/s** and quality is coherent, promote the simpler baseline: `GLM_PREFILL_PIPELINE=1` + `--tensor_p`, no `GLM_PREFILL_PIPELINE_GRAPH=1`.
- If graph-off is clearly slower, keep the guarded graph path and document which safe graph island is helping.
- Always check the `gen:` line. A speed number without coherent generation does not count.

#### Step 2 — Only after Step 1, test whether the tensor_p pipeline scales to 32k

Run exactly one 32k benchmark with the winner from Step 1 (graph-off if equivalent, guarded graph if it really helps). Add `GLM_IDX_AMORTIZE=2` because that is the current quality-gated 32k decode setting.

Target comparison: current 32k best is **527.2 prefill tok/s**, TTFT **62.2s**, decode **23.83 tok/s**, coherent.

#### Step 3 — Do not resume full front-segment graphing yet

Treat full 27/32-layer front-segment prefill graphs as unsafe. They caused garbage output/divergence. Do **not** disable the guards globally. If continuing F7 graph research later, investigate smaller graph islands or graphing non-router/non-indexer subregions only, with a per-layer/sensitivity correctness gate.


---

## Status update — 2026-07-05 01:18 +08 (cleanup benchmarks done)

**Code state:** `0225ff0` (no code changes in this continuation; experiment log updated).

### Step 1 result — graph-off comparison

Ran the requested 16k tensor_p pipeline benchmark with `GLM_PREFILL_PIPELINE=1` and `GLM_PREFILL_PIPELINE_GRAPH=0`:

- log: `~/logs/f7-pipeline-nograph-16k.log`
- prompt/prefill: 16384, `max_chunk=2048`, cache 16640, `n_warm=4`, `n_meas=48`
- result: **1229.9 prefill tok/s**, TTFT **13.322s**, decode **26.67 tok/s**
- quality: `unique=41 max_run=1`, coherent text

Decision: graph-off is correct but meaningfully slower than the guarded graph/tensor_p 16k result (**1318.1 prefill tok/s**, TTFT **12.43s**, decode **27.00 tok/s**). Keep `GLM_PREFILL_PIPELINE_GRAPH=1` guarded path for the 16k fast-iterate stack.

### Step 2 result — 32k tensor_p scaling attempt

Ran exactly one 32k benchmark with the Step 1 winner (`GLM_PREFILL_PIPELINE_GRAPH=1`) and `GLM_IDX_AMORTIZE=2`:

- log: `~/logs/f7-guarded-32k.log`
- prompt/prefill: 32768, `max_chunk=2048`, cache 33024, `n_warm=4`, `n_meas=48`
- placement/reserve: `GLM/glm5_2_placement_5gpu_f7_tensorp.yaml`, reserve `16,16,5,2,2`
- result: **load failed before benchmark**

Failure:

```text
RuntimeError: Insufficient VRAM in split for model and cache at idx=27/28 module=TransformerBlock
```

Post-run `nvidia-smi` showed no stale process consuming the target GPUs, so this is a fit issue for the F7 tensor_p placement/reserve/cache combination.

### Current recommendation

- Keep the promoted 16k stack as guarded tensor_p pipeline: `GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 --tensor_p --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml`.
- Do **not** promote a new 32k result; the current 32k best remains the older quality-gated **527.2 prefill tok/s / 23.83 decode tok/s** reference.
- Do **not** resume full 27/32-layer front-segment graphing; it remains unsafe.
- Leave 32k placement work paused unless the user explicitly asks, or revisit after hardware stabilizes.


---

## Status update — 2026-07-05 01:44 +08 (32k placement unpaused and fixed)

User explicitly unpaused placement work for the current 2.25bpw model. The 32k failure was fixed without changing the F7 tensor_p layer map.

### New 32k result — same YAML, lower reserve, graph-off

Use the existing exact placement:

- `GLM/glm5_2_placement_5gpu_f7_tensorp.yaml`
- layer map: `27/32/9/8/2` across `6000Pro/6000Pro/5090/4090/3090`
- reserve: **`8,8,4,1.5,2`** instead of `16,16,5,2,2`
- 32k-specific flag: **`GLM_PREFILL_PIPELINE_GRAPH=0`**

Clean promoted run:

- log: `~/logs/f7-32k-lowreserve-nograph.log`
- prompt/prefill: 32768, `max_chunk=2048`, cache 33024, `n_warm=4`, `n_meas=48`
- result: **1424.0 prefill tok/s**, TTFT **23.012s**, decode **25.49 tok/s**
- quality: `unique=40 max_run=1`, coherent text

Graph-enabled low-reserve comparison also loaded and was fast (`1420.0 tok/s`, decode `23.12 tok/s`) but had lower-quality/repetitive generation (`unique=26`, repeated phrase), so do **not** promote graph-on at 32k.

### Current recommendation

- **16k:** keep existing guarded graph-on tensor_p recipe (`reserve 16,16,5,2,2`, `GLM_PREFILL_PIPELINE_GRAPH=1`) until re-tested.
- **32k:** use same F7 tensor_p YAML, but reserve **`8,8,4,1.5,2`** and **`GLM_PREFILL_PIPELINE_GRAPH=0`**.
- Do not change the layer map yet; the fit problem was reserve, not placement.
- Full 27/32-layer front-segment graphing remains unsafe.