# CUDA Graph Phase 1: Remaining Problem Analysis

**Date:** 2026-06-20
**Repo:** `/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`

## Current Status

| Component | Status | Detail |
|-----------|--------|--------|
| Graph-friendly params (no graph) | ✅ MATCH | Persistent tensors updated in-place produce identical tokens to baseline |
| Single-layer graph capture → replay | ✅ MATCH | In isolation test, replay output matches direct call |
| CUDA graph basic infrastructure | ✅ WORKS | `torch.cuda.CUDAGraph()` captures and replays ExLlamaV3 ops |
| Full decode with graph | ⚠️ PARTIAL | Fixed for single-layer graphs on `cuda:0`; layer 40 on `cuda:1` captures but replay hits illegal memory access |

## What We Learned

### 1. Input is modified in-place by TransformerBlock.forward()

`TransformerBlock.forward()` calls `RMSNorm.forward(y, params, residual=x)` for both
attention and MLP residual adds. The norm does `x += y` in-place on the residual
tensor. During warmup, this corrupts `static_input`:

```
warmup call 1: static_input modified (residual add changes it)
warmup call 2: static_input already wrong → cascade error
warmup call 3: even worse
capture: captures operations on corrupted input
```

**Fix:** Re-copy `static_input.copy_(x)` before every warmup call and before capture.

### 2. Model uses float32, not float16

The embedding module outputs `float32`. All transformer blocks propagate `float32`.
Creating `static_input` as `torch.half` causes dtype mismatch errors inside the
module's forward pass (e.g., `Half did not match Float` in residual adds).

**Fix:** Use `torch.empty_like(x)` to create `static_input` with the correct dtype.

### 3. cache_seqlens must account for prefill

After prefill, the KV cache already contains `prefill_len` tokens. Decode steps must
start `cache_seqlens = prefill_len`, not `0`.

**Fix:** Pass `prefill_len` to decode functions and use `prefill_len + step`.

## The Core Problem: Capture vs Replay Output Discrepancy

## Resolution

The full decode mismatch was caused by using the tensor contents produced during
CUDA graph capture for decode step 0. Capture-time execution can be affected by
capture setup/cache side effects; the stable execution path is graph replay.

`test_cuda_graph_decode.py` now discards capture output, re-copies the current
hidden state into `static_input`, replays the graph once immediately, and uses
that replay output for step 0. Subsequent steps already used replay output.

Validated on 2026-06-20:

- 256-token final run, `cache_size=512`, `prompt_tokens=64`, target layer 0 on `cuda:0`: tokens matched baseline; baseline 45.9 tok/s, graph 43.8 tok/s.
- 256-token final run, `cache_size=512`, `prompt_tokens=64`, target layer 1 on `cuda:0`: tokens matched baseline; baseline 46.0 tok/s, graph 43.8 tok/s.
- 256-token run, `cache_size=512`, `prompt_tokens=64`, target layer 40 on `cuda:1`: baseline completed at 46.0 tok/s and graph capture succeeded, but graph replay failed with illegal memory access before correctness/speed could be measured.

Additional fixes added after probing non-default-device capture:

- create/capture/replay under `torch.cuda.device(target_device)`; without this, layer 40 failed capture in RMSNorm allocation with `operation not permitted when stream is capturing`
- clear `params["dev_cache"]` before each decode step because `cache_seqlens` / `positions` are updated in-place while `get_for_device()` caches read-only device copies

Next problem: isolate the `cuda:1` replay illegal memory access by graphing smaller layer-40 subsections (RMSNorm-only, QKV-only, attention-only, MLP-only). Do not treat this as ready for per-device graphing yet.


Update: `debug_cuda_graph_layer_scope.py` now implements these subsection probes with scopes `attn_norm`, `qkv`, `attention`, `mlp_norm`, `mlp`, and `block`. In the current session, the new harness and existing `test_cuda_graph_decode.py` both fail at autosplit load with `Insufficient VRAM in split for model and cache`, so restore a loadable runtime split before continuing the layer-40 isolation sequence.

The original analysis below is kept for context.

### Observed Behavior

In the isolation test (single layer, no other modules in the loop):

```
REF  = mod.forward(pristine.clone(), fresh_params)   # Direct call
WARMUP = 3x mod.forward(static_input, params)        # Discard output, re-copy input
CAPTURE: with torch.cuda.graph(graph):
           static_output = mod.forward(static_input, params)
REPLAY: static_input.copy_(pristine); graph.replay()

Compare CAPTURE output vs REF:  FAIL (max_diff ~160)
Compare REPLAY output vs REF:   OK (max_diff 0)
```

### Why This Is Puzzling

CUDA graphs record a sequence of GPU operations. During replay, those same
operations execute with the same tensor addresses. If capture output differs
from replay output (given same input data), one of these must be true:

1. The graph records some operations that depend on state that changed between
   capture and replay
2. Some operations are baked in as constants during capture, and those constants
   happen to match the replay-time state
3. The comparison itself is confounded by side effects (cache modification)

### Leading Hypothesis: Cache State Changes

The `ref` call modifies the KV cache. If `ref` is called BEFORE capture (correct
comparison order), the cache state during capture differs from what `ref` saw.
But if the same KV data is written to the same position, the cache content
should be identical — unless the *number* of writes matters.

During capture, the warmup calls also write to the cache (3 extra writes at the
same position with the same data). The cache content should be the same, but
perhaps some internal cache metadata (not the KV values themselves) differs.

### Alternative Hypothesis: Graph Op Recording

Some ExLlamaV3 custom CUDA kernels (`ext.exl3_mgemm`, `ext.rope`, flash
attention dispatch) may not fully support CUDA graph capture. During capture,
some kernel output tensors might be "baked in" as constant values rather than
recorded as operations. During replay, those baked-in constants would be reused
unchanged, which could coincidentally match the correct output.

### Alternative Hypothesis: Params Dict Mutation

`TransformerBlock.forward()` modifies `params` in-place (e.g., setting
`params["residual"] = x`). While most uses of `params["residual"]` appear to
pass the tensor by keyword argument rather than reading from the dict, there
may be a path that reads `params["residual"]` and sees the stale warmup value.

## How to Debug Further

1. **Fix comparison order**: Always compute `ref = mod.forward(pristine.clone(), fresh_params)`
   BEFORE warmup, so cache state is identical for both reference and capture.

2. **Test without warmup**: Capture the graph with NO warmup calls. If capture
   output matches reference, warmup side effects are the cause.

3. **Test with cache clone**: Use a temporary copy of the cache for the reference,
   isolating cache state changes.

4. **Instrument cache writes**: Log which positions in the KV cache are written
   during warmup, capture, reference, and replay. Verify they're identical.

5. **Incremental graph scope**: Start by capturing only a subgraph (e.g., just
   attention norm, then add attention, then add MLP) to find which operation
   causes the discrepancy.

6. **PyTorch graph debugging**: Use `torch.cuda.graph_pool_handle()` and
   `torch.cuda.is_current_stream_capturing()` to verify graph state during
   capture.

## Next Steps After Fix

Once the isolation test passes (capture output matches reference, replay matches
reference, with and without warmup), integrate into the full decode loop:

- Phase 1 complete: Single layer graph capture with correct tokens
- Phase 2: Make decode state fully graph-friendly (preallocate all dynamic tensors)
- Phase 3: Per-device graph capture (all layers on one GPU)
- Phase 4: Full decode-step graph capture
