# CUDA Graph Decode Handover

**Date:** 2026-06-19
**Repo:** `/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`
**Latest relevant commits:**

- `6a1055d` Avoid per-token CPU sync in decode benchmark
- `1c36eaa` Avoid decode profiling overhead when disabled
- `c9ae151` Instrument MiniMax decode profiling

## Goal

Improve **decode throughput** in inference code itself, not via runtime layer split / reserve tuning.

Current stable mode is still `hybrid_qtile`: sparse Q-tile prefill, dense/flash decode. For decode work, focus on the stable dense decode path first.

## Important current findings

### 1. `hybrid_qtile` decode does not use sparse decode/indexer

In stable `hybrid_qtile`, MiniMax sparse attention is used for prefill only. During decode (`seqlen == 1`), `should_run_minimax_m3_sparse_attention_triton()` does not run the sparse path for hybrid modes, so decode goes through normal dense/flash attention.

Implication: optimizing `minimax_m3_index_decode_torch()` or sparse decode kernels will not improve stable `hybrid_qtile` decode unless the runtime mode is changed to a sparse-decode mode. For the stable path, optimize normal decode blocks / launch overhead.

### 2. Profile summary points to graph/launch work

Profiled command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 12800 --min-prompt-tokens-list 12000 --decode-tokens 256 \
  --warmups 1 --repeats 1 --modes hybrid_qtile \
  --reserve-per-device 3,2,1,1,1,1 \
  --max-chunk-size 4096 --prefill-chunk-size 4096 \
  --decode-profile --save-tokens hybrid_qtile_model_decode_profile
```

Profile-mode result: prefill ~1579.8 tok/s, decode ~29.5 tok/s. Profiling adds synchronization overhead, so use proportions, not absolute speed.

Repeat profile totals over 256 decode tokens:

- `model_forward`: ~8475 ms
- `model_prepare`: ~75 ms
- `attn_total`: ~3412 ms
- `mlp`: ~3271 ms
- `attn_norm`: ~166 ms
- `mlp_norm`: ~140 ms
- Attention sub-phases:
  - `project_qkv`: ~964 ms
  - `dense_decode_attn`: ~951 ms
  - `project_o`: ~668 ms

Conclusions:

- `prepare_for_device` / GPU-to-GPU transfer is small in this run, so async transfer is lower priority right now.
- Attention and MLP are similar-sized. A narrow single-kernel optimization is unlikely to produce a large decode win alone.
- The remaining time inside `model_forward` suggests launch/scheduling/small-op overhead is significant.
- CUDA graph / fixed-shape decode capture is the most likely high-impact code direction.

### 3. QKV is already partially fused

Decode `project_qkv()` already uses fused modules when available:

- `multi_qg` for Q + gate
- `multi_kv` for K + V

So a simple “fuse QKV” patch is unlikely to be the immediate big win for MiniMax-M3 here.

### 4. Benchmark decode loop is now real greedy and avoids `.item()` sync

`bench_minimax_m3_sparse_attention.py` now:

- feeds each argmax token into the next decode step
- stores generated token tensors on GPU during timing
- moves token IDs to CPU only after timing

Non-profile validation command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 12800 --min-prompt-tokens-list 12000 --decode-tokens 256 \
  --warmups 1 --repeats 1 --modes hybrid_qtile \
  --reserve-per-device 3,2,1,1,1,1 \
  --max-chunk-size 4096 --prefill-chunk-size 4096 \
  --save-tokens hybrid_qtile_no_item_sync
```

Result: prefill ~1568.2 tok/s, decode ~41.4 tok/s. Prior non-profile baseline after profiling guards was ~41.6 tok/s, so instrumentation is effectively gated when disabled.

Generated token symptom for this synthetic benchmark prompt: repeated pattern `758, 4941, 355, 58, 517, ...`. This has been consistent across real-greedy runs and should be noted, but the benchmark is primarily for speed/regression comparison.

## Relevant files

### Decode loop / model scheduling

`exllamav3/model/model_ls.py`

- `forward_ls()` around line ~270 is the decode layer loop.
- It iterates `self.modules`, sets `params["layer_instance"]`, calls:
  - `module.prepare_for_device(x, params)`
  - `module.forward(x, params)`
- Profiling hooks now measure `model_prepare` and `model_forward` when `params["minimax_m3_decode_profile"]` is enabled.

This is the likely place to start reasoning about full decode-step CUDA graph capture, but full multi-GPU graph capture is risky.

### Transformer block

`exllamav3/modules/transformer.py`

- `forward()` calls attention norm, attention, MLP norm, MLP, and residual logic.
- Profiling hooks measure:
  - `attn_norm`
  - `attn_total`
  - `mlp_norm`
  - `mlp`
- Normal decode avoids profiling wrapper/lambda overhead unless profile is enabled.

This may be a safer first place for a layer-local graph prototype.

### Attention module

`exllamav3/modules/attn.py`

- `decode_flash_attn()` is the stable dense decode attention path.
- Profiling hooks measure:
  - `project_qkv`
  - `dense_decode_attn`
  - `project_o`
  - `indexer` and `sparse_decode_attn` only when sparse decode path is used.
- `run_minimax_m3_indexer()` is not hot for stable `hybrid_qtile` decode because sparse decode path is not used.

### Benchmark

`bench_minimax_m3_sparse_attention.py`

Useful flags:

- `--modes hybrid_qtile`
- `--decode-tokens 256`
- `--decode-profile`
- `--save-tokens PREFIX`
- `--decode-indexer-backend torch|triton` exists, but Triton decode indexer is experimental and not default.

### Experiment log

`experiment_result.md`

Recent entries include:

- Triton decode-indexer experiment
- decode profiling instrumentation
- profiling guard validation
- `.item()` sync removal benchmark

Update this file after every new test/benchmark/experiment.

## Tests to run before/after changes

```bash
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_runtime_toggles.py \
  tests/test_minimax_m3_indexer.py
```

Expected currently: **32 passed**.

## Suggested CUDA graph implementation plan

### Phase 0: Keep graph work gated

Add new params rather than changing default behavior immediately, e.g.:

- `params["decode_cuda_graph"] = False`
- maybe `params["decode_cuda_graph_scope"] = "layer" | "device" | "full"`

Start with default disabled.

### Phase 1: Minimal layer-local prototype

Do not start with full multi-GPU decode graph. Start with the smallest safe capture scope:

1. Pick one transformer layer on one device.
2. Capture fixed-shape `seqlen == 1`, batch 1 layer forward if feasible.
3. Reuse static input/output tensors.
4. Copy current hidden state into the static input before replay.
5. Replay graph and copy/read static output.
6. Verify token output is identical to non-graph for a short decode.

Why layer-local first:

- avoids cross-device graph complexity
- isolates allocation/capture issues
- helps discover which ops allocate or are graph-unsafe
- can be expanded to per-device or full-step graph later

Likely pitfalls:

- dynamic `params` fields (`layer_instance`, positions, cache seqlens)
- in-place paged KV cache updates during attention
- allocations inside forward path
- attention backend compatibility with graph capture
- Python-side conditionals based on changing positions/cache lengths

### Phase 2: Make decode state graph-friendly

CUDA graphs need stable addresses and shapes. Likely requirements:

- preallocate static decode input tensors per graph scope
- preallocate static position / position_ids / cache_seqlens views or tensors
- update values in-place, not replace tensors
- avoid `.contiguous()` or `.to()` allocations inside captured region where possible
- avoid creating new tensors inside captured region

Watch these params/state items:

- `params["position"]`
- `params["positions"]`
- `params["position_ids"]`
- `params["cache_seqlens"]`
- `params["block_table"]`
- `params["layer_instance"]`

### Phase 3: Per-device graph before full multi-GPU graph

If layer-local works, next likely step is per-device graph capture:

- capture all consecutive modules resident on one GPU
- graph input is hidden state entering that device segment
- graph output is hidden state leaving the segment
- handle inter-device transfer outside graph initially

This preserves correctness and avoids multi-device graph complexity, while reducing many per-layer launches on each GPU.

### Phase 4: Full decode-step graph only after per-device graph is stable

Full graph would include all layers plus transfers and logits path. This is highest risk because of multi-GPU and mutable decode state.

## Correctness requirements

Do not report a CUDA graph speed result as successful unless correctness is checked.

Minimum checks:

1. Unit tests still pass.
2. Short real-greedy decode token sequence matches non-graph exactly for same prompt.
3. Longer 256-token benchmark runs without repeated NULs/newlines/crashes.
4. Save token files with `--save-tokens` and compare graph vs non-graph.

Suggested benchmark comparison once graph prototype exists:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 12800 --min-prompt-tokens-list 12000 --decode-tokens 256 \
  --warmups 1 --repeats 1 --modes hybrid_qtile \
  --reserve-per-device 3,2,1,1,1,1 \
  --max-chunk-size 4096 --prefill-chunk-size 4096 \
  --save-tokens graph_compare
```

If adding a graph flag to benchmark, run both disabled and enabled in the same or paired commands and compare saved tokens.

## Current known experimental dead ends / lower priority

### Triton decode indexer

Implemented experimental `minimax_m3_index_decode_triton()` and backend flag `minimax_m3_decode_indexer_backend`, but it is not default.

Reason not priority now:

- stable `hybrid_qtile` decode does not use sparse decode/indexer
- first benchmark attempt with sparse/triton mode was not useful before greedy-loop fix
- no evidence it helps stable decode

### Layer split / reserve tuning

Out of scope for this phase per user instruction. Focus on inference code improvements, not runtime deployment knobs.

### Async transfer

Profile shows `model_prepare` only ~75 ms over 256 tokens in current run, so async transfer is not the first code target.

## Commit policy reminder

This repo requires committing completed code/test/docs changes after validation. Also update `experiment_result.md` after every test, benchmark, or experiment.
