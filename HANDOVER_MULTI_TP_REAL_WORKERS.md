# HANDOVER: Multi-TP via real worker process per output device (Phase 3, Option 2a)

## Goal

Remove the only blocker preventing multiple concurrent `tp` segments in the segmented PP+TP topology
(`tp -> tp -> ls`, a.k.a. vLLM-style `pp + tp`). This unlocks Meo's exact target hardware topology:

```text
segment 0: tp devices [0,1]  (e.g. 2× RTX 6000)   layers 0..39
segment 1: tp devices [2,3]  (e.g. 4090 + 3090)    layers 40..49
segment 2: ls devices [4]    (overflow)            layers 50..59 + epilog
```

Current state (2026-06-23, see `experiment_result.md` + `HANDOVER_SEGMENTED_PP_TP_TOPOLOGY.md`):
segmented topology supports **exactly one `tp` segment + any number of `ls` segments**, correctness-validated
on mini4 sandwich. `tp_count > 1` is rejected by a fail-fast guard in `compile_segments`
(`exllamav3/model/model_segmented.py:215`).

This document specifies Option 2(a): **spawn a real worker process for every TP output device** instead of
running it in-process as a pseudo-worker.

---

## Root cause (verified against code — corrects a slight mis-statement in the prior handover)

The prior handover blamed "one native C `pg` global context." That is **not** accurate. I confirmed:

- Every native `pg_*` function takes `uintptr_t ctx` as an explicit, per-instance argument
  (`exllamav3_ext/parallel/context.cu:8`, `barrier.cu:26`, `all_reduce.cu:232`, `gather.cu`, `broadcast.cu`).
- There is **no global** `PGContext`. Each `TPBackendNative` is keyed by a unique `uuid` and owns its own SHM
  region. The native backend is per-instance at the C level and could host multiple groups.
- The NCCL backend's limitation is likewise not "one communicator per process" — a process *can* hold multiple
  NCCL communicators — but **one process binds to one CUDA device / one default-PG rank**.

The **actual** blocker is the in-process pseudo-worker model:

- `Model_TPMixin.create_tp_context` (`exllamav3/model/model_tp.py:76`) runs each segment's **output device**
  synchronously in the **main process** as a `PseudoParentConn` (`model_tp_fn.py`), while all other devices are
  real spawned `multiprocessing.Process` objects.
- A second TP segment requires its output device to *also* be a pseudo-worker in the main process.
- The main process is **one process = one CUDA "current device" = one rank**. It cannot simultaneously be device
  0 (segment 1 output) and device 2 (segment 2 output). `torch.cuda.set_device` is last-set-wins.
- For NCCL this surfaces as a hang at the second `dist.init_process_group` (the main already holds a default PG).
  For native it surfaces as `CPU reduce wait timeout` (device-context confusion + the CPU `-1` helper reducing
  against the wrong active set). `diag_multi_nccl.py` already proves the default-PG-twice failure.

**Therefore: the in-process pseudo-worker model is fundamentally incompatible with >1 TP segment on both
backends. The fix is to stop running the output device in-process.**

---

## Core idea (Option 2a)

Every TP device — **including the output device** — becomes a real spawned `Process`. The main process becomes a
pure orchestrator that is a member of **no** process group. This is the standard serving topology (vLLM, Ray).

This is a small semantic change in disguise:

- The NCCL/native configuration per segment is **identical** to today: same `world_size = len(active_devices)`,
  same `rank = active_devices.index(device)`, same unique `init_method`/`uuid` per segment. The segmented loader
  already calls `create_tp_context` once per TP segment with disjoint device sets and disjoint init methods.
- The **only** thing that changes is *which process* executes the output-device rank: main process → spawned
  worker. Remove the main from every PG → two (or more) disjoint per-segment PGs coexist trivially.

### The one genuinely new mechanism: the return channel

Today the output-device result (logits / argmax / boundary hidden state) lives **in the main process** because
the pseudo-worker ran there — zero-copy return. With a real output worker, the result is a CUDA tensor inside
the worker process and must be transported back to the main process.

Segment edges are pipeline-sequential, so this is **one return per segment edge per forward**, not per layer:

| case | result tensor | size (MiniMax-M3, hidden ≈ 6144) |
|------|---------------|----------------------------------|
| decode, last TP segment | argmax token id | scalar |
| decode, `return_hidden` non-last TP segment | `[1, hidden]` bf16 | ~12 KB |
| prefill, `return_hidden` non-last TP segment | `[seq, hidden]` bf16 | ~16 MB / 2k tokens |

All negligible vs. PCIe bandwidth and prefill compute.

---

## Return channel design (two options; recommend Option A)

### Option A — worker-owned return arena (recommended)

Reuse the proven `SMProducer` / `SMConsumer` pair (`exllamav3/model/model_tp_shared.py`), reversed:

- Output worker constructs an `SMProducer` (return arena) and, as its first pipe message, sends
  `("return_init", producer.export())`.
- Main lazily constructs the matching `SMConsumer` from that descriptor.
- For each result-bearing dispatch, the worker does `desc = return_producer.send(result.cpu())` and
  `conn.send(("result", desc))`; the main does `result = return_consumer.recv(desc, cuda=True)` which lands the
  tensor on the output device (main sets its current device to the segment's output device before `recv`).

Pros: reuses proven, caching-capable, arena-amortized code; symmetric with the input direction. This is the same
transport the input already uses, just producer↔consumer swapped and owned by the other side.

Lifecycle: the return producer is closed when the worker receives `"quit"` (it already tears down in `quit()`).
Main closes the consumer in `destroy_tp_context`.

### Option B — per-tensor `share_memory_()` shortcut (minimal first cut)

Worker does `result.share_memory_()` and sends the shared handle over the pipe; main reconstructs the tensor.
This is exactly the `share_memory` fallback branch already implemented in `SMProducer.send`
(`model_tp_shared.py`). Zero new infrastructure, but one IPC handle per result tensor and no caching. Acceptable
for ≤1 result tensor per forward (our case).

**Recommendation:** implement **Option A**. It is the same transport already trusted for the input path, the
init handshake is ~10 lines, and it avoids CUDA-IPC-handle lifetime subtleties (sender-alive guarantees) that
Option B introduces for larger tensors. If a faster cut is desired for a first proof-of-life, Option B is viable
and can be upgraded to A without touching call sites.

---

## Per-file changes

### `exllamav3/model/model_tp.py` (`Model_TPMixin`)

1. **`create_tp_context`** (`~line 76`): add a `pseudo_output: bool` parameter. When `False`, the
   `if self.tp_output_device == device:` branch spawns a real `Process(target=mp_model_worker, ...)`
   instead of constructing `PseudoParentConn`. When `True`, behavior is unchanged (validated fast path).

   - The spawned output worker must be the **native backend master** (it currently is, via
     `PseudoParentConn` calling `init_pg(..., master=True)` at `model_tp_fn.py:637`). Pass `master=True`
     to `mp_model_worker` for the output device and `master=False` for the rest (single source of master
     per group is preserved).

2. **`_load_tp`** (`~line 290`): thread `pseudo_output` through. The segmented loader computes it from
   `tp_count == 1` (see below). Direct (non-segmented) `_load_tp` callers default `pseudo_output=True`
   so existing single-TP behavior is byte-identical.

3. **`destroy_tp_context`** (`~line 130`): remove the `device == self.tp_output_device` special case.
   With a real output worker, the quit/join loop already covers it uniformly. When `pseudo_output=True`,
   the existing `self.mp_parent_conn[self.tp_output_device].quit()` path is kept (gated).

4. **Return-path routing** — `tp_worker_result`, `tp_worker_dispatch_single`, `tp_dispatch_master`:
   when `pseudo_output=False`, results from the output device arrive as `("result", desc)` tuples over the
   pipe and must be reconstructed via the segment's return `SMConsumer` (Option A) instead of plain `recv()`.
   Non-output workers and functions that return `None` (`tp_dispatch_all`, `tp_cache_page_copy`,
   `tp_rotate_cache_pages`, `mp_cpu_reduce`) are unaffected — their results are `None` and need no transport.

   Concrete: add `self._recv_output_result(seg_output_device)` that pops a `("result", desc)` message and
   returns `self.return_consumers[seg_output_device].recv(desc, cuda=True)`. The dispatch helpers detect
   `device == self.tp_output_device` and route through it.

5. **Ordering invariant** (`tp_worker_dispatch_multi`, `tp_worker_wait_multi`): the "output device last"
   rule exists specifically so the synchronous pseudo-worker does not block in a collective before children
   are dispatched (`model_tp.py` docstrings at `tp_worker_dispatch_multi`/`wait_multi`). With a real async
   output worker that hazard vanishes, but **keep output-device-last ordering** for minimal churn and
   deterministic result order. Document that it is now a convention, not a correctness requirement.

### `exllamav3/model/model_tp_fn.py`

6. **`mp_model_worker`** (`~line 91`): for the output device, construct the return `SMProducer` after
   `init_pg`, then send `("return_init", return_producer.export())` as the first message. In the dispatch
   loop, when a function returns a CUDA tensor that must come back to main (`mp_model_forward` with
   `return_hidden`, `mp_model_forward_lm_head_argmax`, `mp_model_forward_embedding`), send
   `("result", return_producer.send(t.cpu()))` instead of `conn.send(t)`. Functions returning `None` or
   small CPU objects are unchanged.

   - Gate the return-producer behavior on `device == output_device` so non-output workers keep the existing
     `conn.send(result)` path.

7. **Keep `PseudoParentConn` / `PseudoChild` / `PseudoChildConn`** intact. They remain the
   `pseudo_output=True` fast path. Do **not** delete them.

### `exllamav3/model/model_segmented.py`

8. **`compile_segments`** (`line 215`): replace the hard `tp_count > 1` rejection with logic that records
   `pseudo_output = (tp_count == 1)` per TP segment. When `tp_count >= 2`, all TP segments use
   `pseudo_output=False`. Store this on the `ModelSegment`/`SegmentSpec` so the loader passes it into
   `_load_tp`.

9. **`_load_segmented`** (`~line 270`): pass `seg.pseudo_output` into `_load_tp`. Everything else
   (per-segment context capture/restore via `TPContext`, disjoint device sets, disjoint init methods) already
   supports multiple independent worker pools — that is exactly why the singleton-capture machinery was built.
   No structural change beyond the flag.

10. **`TPContext`**: add `pseudo_output: bool` and `return_consumers: dict` fields so each segment's return
    channel is owned and torn down with its context.

11. **`forward_segmented` / `prefill_segmented`**: logic unchanged. `forward_tp(..., return_hidden=True)`
    for non-last TP segments now returns a tensor obtained via the return channel instead of the in-process
    pseudo-worker. The call site does not change — the transport is internal to `forward_tp`.

12. **Cache fanout** (`tp_cache_page_copy`, `tp_rotate_cache_pages`, `tp_dispatch_all`): unchanged. They
    loop over TP contexts and dispatch to all active devices; the output device is now a real pipe but these
    functions return `None`, so no return transport is needed.

### `exllamav3/model/model_tp_shared.py`

13. No changes required for Option A. `SMProducer`/`SMConsumer` already support the reversed
    worker-producer / main-consumer layout (the local-consumer branch at `SMConsumer.__init__` confirms the
    direction is symmetric; here the producer is simply in a different process than the input producer).

---

## NCCL configuration is unchanged (this is the key enabler)

Emphasize in review: **no change to world size, ranks, or init method.** Each segment already gets its own
`create_tp_context` call with its own `init_method = tcp://127.0.0.1:<freeport>` and its own `uuid`
(`model_tp.py:62`, `model_tp_backend.py`). Segments 0 and 1 therefore form two fully disjoint NCCL groups on
disjoint device sets. The only blocker was the main process being a rank in both; making the output device a
real worker removes the main from every group. Two disjoint groups then coexist with zero extra coordination.

There are **no cross-segment collectives**. Segment edges are plain `tensor.to(device)` hidden-state copies,
same as the already-validated single-TP segmented path.

---

## Lifecycle and teardown

- **Spawn:** per segment, `_load_tp` → `create_tp_context(pseudo_output=...)` spawns `len(devices)` CUDA
  workers + one CPU `-1` helper (unchanged). For `pseudo_output=False` the output worker additionally owns a
  return producer and performs the `return_init` handshake.
- **Return handshake:** main blocks on `conn.recv()` once per output worker at load time to receive
  `("return_init", export_dict)` and build the `SMConsumer`. This is a tiny, one-time cost per segment.
- **Teardown:** `_destroy_all_segment_tp_contexts` already iterates segment contexts and calls
  `destroy_tp_context`. With the pseudo special-case removed, all workers (incl. output) quit+join uniformly.
  The return `SMProducer` is closed inside each worker's `quit()`; the main's `SMConsumer` is closed in
  `destroy_tp_context`.
- **CPU `-1` helper:** already a real spawned process today (`device == -1` is not the output device, so it
  already takes the `Process` branch). No change.

---

## Correctness validation plan (mandatory per AGENTS.md)

Project rules require generation correctness, not just speed, and require running the full 3bpw model.

1. **Regression — single-TP must stay byte-identical.** With `pseudo_output=True` (the gated fast path),
   re-run `topo_mini4_tp2_ls.yaml` dense + hybrid and confirm greedy tokens are unchanged vs the 2026-06-23
   reference. This proves the gating did not perturb the validated path.

2. **Multi-TP on mini4 sandwich.** `tp(layers[0,1) on [0,1]) -> tp(layers[1,2) on [2,3]) -> ls(layers[2,4)+epilog on [4])`.
   Compare greedy tokens to the single-TP `hybrid_pp_tp` reference at 2k. Must be byte-identical in both
   dense and hybrid sparse modes. Generation must be non-degenerate (no NULs, no repeated-token collapse).

3. **Full 3bpw model** at `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`:
   run `tp -> tp -> ls` and compare greedy token IDs to current layer-split at **2k / 8k / 16k / 32k**.
   Record command, `CUDA_VISIBLE_DEVICES`, layer split, cache size, prefill chunk size, decode tokens,
   generated token IDs, prefill/decode tok/s. Use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

4. **Backend matrix:** validate multi-TP on both `native` and `nccl` for the mini4 case (the blocker
   affected both, so both must be shown fixed).

5. **Cache fanout sanity:** with multi-TP, run a sequence that triggers `tp_cache_page_copy` /
   `tp_rotate_cache_pages` (e.g. a prompt that fills then rotates pages) and confirm no hang and correct
   continuation tokens.

Log every run in `experiment_result.md` with the fields required by AGENTS.md.

---

## Risks and mitigations

| risk | likelihood | mitigation |
|------|-----------|------------|
| Return-channel CUDA-IPC / SHM lifetime bug corrupts a boundary tensor | medium | Option A uses host-SHM bounce (proven for input). Add a tiny per-forward checksum/sha of the boundary tensor in a `EXL_TP_DEBUG` path during validation. |
| Single-TP regression from the `pseudo_output` flag threading | low | Gate keeps the exact current code on `True`; step 1 of validation catches it on mini4. |
| Output worker not set as native `master` → SHM not created → workers time out | medium | Single `master=True` per group, on the output worker. Add an assert in `create_tp_context` that exactly one worker is master. |
| Two NCCL groups on one machine contend / NCCL env | low | Disjoint device sets, disjoint init methods — already the design. If NCCL warns about multiple groups, set `NCCL_BLOCKING_WAIT`/timeouts as today. |
| Decode latency regression from removing in-process output | low | Decode result is a scalar; one SHM send of a scalar is sub-microsecond. Measure; if real, keep `pseudo_output=True` for the *last* TP segment only (final lm_head stays in-process). |
| Process-spawn cost / stability with more workers | low | Same spawn method (`spawn`, `file_system` strategy) as today; just one more `Process` per TP segment. |

---

## Implementation steps (ordered, each independently verifiable)

1. **Return channel, isolated.** Build a standalone `diag_` that spawns one output worker with a return
   `SMProducer`, exchanges `return_init`, and round-trips a `[seq, hidden]` bf16 tensor + a scalar. Verify the
   main reconstructs both exactly. → *verify: byte-exact round trip, checksums match.*

2. **`create_tp_context(pseudo_output=False)` for a single TP segment.** Spawn a real output worker, perform
   the `return_init` handshake, wire `tp_worker_result`/`tp_dispatch_master` to the return consumer. Run the
   existing **single**-TP topology with `pseudo_output=False` forced. → *verify: mini4 single-TP greedy tokens
   byte-identical to the `pseudo_output=True` reference (proves the real-worker path equals the pseudo path).*

3. **Lift the guard.** In `compile_segments`, allow `tp_count >= 2`, set `pseudo_output=False` for all TP
   segments when `tp_count >= 2`, keep `True` when `tp_count == 1`. → *verify: `tp -> tp -> ls` loads without
   hang on mini4, both `native` and `nccl`.*

4. **Multi-TP correctness on mini4.** → *verify: byte-identical greedy tokens vs single-TP reference, dense +
   hybrid, non-degenerate.*

5. **Full 3bpw validation.** → *verify: token-ID match vs layer-split at 2k/8k/16k/32k; record speed.*

6. **Cleanup.** Remove any now-dead branches introduced only for the prototype; confirm
   `_destroy_all_segment_tp_contexts` tears down all workers cleanly (no orphans via `nvidia-smi`).

Each step commits independently (repo is in active working mode; incremental commits are fine).

---

## Explicitly out of scope (non-goals)

- GPU reuse across segments (still disallowed; each GPU belongs to one segment).
- Per-layer non-contiguous placement, automatic topology search, arbitrary DAG, pipelined batch scheduling.
- Expert-parallel routing across segment boundaries.
- Making the pseudo-worker path faster or unifying it with the real-worker path (keep both; unify only if a
  later experiment shows the pseudo path is not worth maintaining).
- Approach 2(b) (`dist.new_group()` to keep in-process output): rejected. A process holding multiple NCCL
  communicators still binds each to one device, and a process can be the in-process output for at most one
  segment. There are no cross-segment collectives, so `new_group` adds a global rendezvous for zero benefit.
  The only salvageable slice ("final segment stays in-process") is a minor optimization layered on top of 2(a)
  and gives nothing for `tp -> tp -> ls` (the final segment is `ls`, already in-process).

---

## Open questions

1. **Keep the pseudo-worker at all?** First cut keeps it gated (`pseudo_output=True` for `tp_count == 1`) to
   avoid re-validating the single-TP path. If step 2 shows the real-worker path is byte-identical and equally
   fast, a follow-up can delete the pseudo path entirely to halve the maintenance surface. Decision deferred
   until step 2 passes.
2. **Return Option A vs B.** Default A; if the `return_init` handshake proves fiddly on the first cut, ship B
   (`share_memory_`) for the proof-of-life and upgrade to A.
3. **Decode latency.** If multi-TP decode regresses measurably vs single-TP pseudo, consider keeping the
   *final* TP segment in-process only (its output is the lm_head argmax, a scalar). This is the one place the
   pseudo path could still pay off.
