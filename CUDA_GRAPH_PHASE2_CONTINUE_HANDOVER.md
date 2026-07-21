# CUDA Graph Phase 2 Continue Handover

Date: 2026-06-20
Repo: `/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`

## Runtime requirements

Always run MiniMax-M3 ExLlamaV3 load/bench/debug commands with:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5
PYTHONPATH=.
```

Use `--reserve-per-device 0,0,0,0,0,0` unless intentionally testing a split change.

## Logging policy

Do **not** dump every failed probe into `experiment_result.md`. Keep concise notes only for:

- good/correct findings
- clear dead ends
- results that materially change the next action

A short line in the instructions/top summary is enough for most diagnostics.

## Important recent code commit

Recent diagnostic commit from previous session:

```text
03ec156 Add CUDA graph cache isolation diagnostics
```

Relevant files:

- `test_cuda_graph_decode.py`
  - Added diagnostics:
    - `--separate-decode-cache`
    - `--sparse-attention`
    - `--dense-attn`
    - `--graph-sync-all-devices`
    - `--graph-progress-every`
    - `--graph-warmups`
- `debug_cuda_graph_layer_scope.py`
  - Added `--advance-replay-seqlen` to mutate `cache_seqlens`/`positions` before each replay.
- `inspect_cuda_graph_plan.py`
  - New helper to print autosplit fwd-module layer/device placement.
- `experiment_result.md`
  - Top instructions contain concise current findings.

## Current autosplit placement

Command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python inspect_cuda_graph_plan.py \
  --cache-size 512 --reserve-per-device 0,0,0,0,0,0 --prefill-chunk-size 64
```

Layer groups:

```text
cuda:0: layers 0-37   RTX PRO 6000
cuda:1: layers 38-47  RTX 5090
cuda:2: layers 48-55  RTX 4090
cuda:3: layers 56-59  RTX 3090, plus final RMSNorm + Linear
```

## Known correct / useful findings

### Separate graph cache matters

`test_cuda_graph_decode.py` originally ran baseline decode first, then graph decode against the same cache. That contaminated graph decode cache state.

`--separate-decode-cache` pre-fills a second cache for graph decode. This fixes short layer-56 graph replay.

Example successful short check:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 3 \
  --layer-idx 56 --reserve-per-device 0,0,0,0,0,0 \
  --prefill-chunk-size 64 --separate-decode-cache --graph-progress-every 1
```

Result: token-identical for 3 tokens.

### `cuda:2` segment/layers are good

Layer 50 and layer 55 on `cuda:2` pass 256-token full-decode graph replay with separate cache.

Layer 55 command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 \
  --layer-idx 55 --reserve-per-device 0,0,0,0,0,0 \
  --prefill-chunk-size 64 --separate-decode-cache
```

Result: `OK TOKEN MATCH`, graph slower than baseline as expected for single-layer graph.

### Final `cuda:3` single-layer graph replay is now correct with CPU argmax

New diagnostics in `test_cuda_graph_decode.py`:

- `--graph-stop-after-target`
- `--graph-stop-after-target-plus-modules N`
- `--graph-force-baseline-tokens`
- `--graph-sync-after-logits`
- `--graph-cpu-argmax`

Findings:

- Layer 57 graph replay plus downstream layer 58, layer 59, final RMSNorm, and final Linear completed 256 baseline-driven steps when token selection was skipped.
- Full layer-57 decode still fails by graph step 2 / `seqlen=203` with the normal CUDA logits argmax path, even when next tokens are baseline-forced and `--graph-sync-after-logits` is enabled.
- With `--graph-cpu-argmax`, layers 56, 57, 58, and 59 on `cuda:3` all pass 256-token full-decode single-layer graph replay with `OK TOKEN MATCH`.
- Conclusion: the previous final-segment blocker is a test-harness CUDA argmax/token-selection interaction after graph decode, not intrinsic target-layer graph replay failure.

Layer 57 successful command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 \
  --layer-idx 57 --reserve-per-device 0,0,0,0,0,0 \
  --prefill-chunk-size 64 --separate-decode-cache \
  --graph-progress-every 50 --graph-cpu-argmax --graph-sync-after-logits
```

Result: `OK TOKEN MATCH` for 256 tokens; baseline 47.0 tok/s, graph 42.9 tok/s. Layers 56/58/59 also passed 256 tokens with `--graph-cpu-argmax`.

## Current Phase 2 status

Same-device segment graph prototype now exists: `test_cuda_graph_segment_decode.py`.

Validated results:

- `cuda:2` layers 48-55, 256 decode tokens, normal CUDA argmax: `OK TOKEN MATCH`; baseline 47.6 tok/s, graph 44.3 tok/s.
- `cuda:2` layers 48-55, 256 decode tokens, `--graph-cpu-argmax`: `OK TOKEN MATCH`; baseline 47.8 tok/s, graph 43.2 tok/s.
- `cuda:3` layers 56-59, 256 decode tokens, `--graph-cpu-argmax`: `OK TOKEN MATCH`; baseline 47.8 tok/s, graph 42.7 tok/s.

Additional latest results:

- `--graph-no-replay-sync` is correctness-safe for one-segment replay but did not materially improve throughput: `cuda:2` layers 48-55, 256 tokens, baseline 47.5 tok/s, graph 44.0 tok/s.
- Two graphs on the same device work: `cuda:2` layers 48-51 + 52-55, 256 tokens, `OK TOKEN MATCH`, baseline 47.5 tok/s, graph 44.2 tok/s.
- Cross-device two-graph capture currently fails: 48-55 on `cuda:2` then 56-59 on `cuda:3` fails while capturing the second graph with `cuBLAS assert: CUBLAS_STATUS_EXECUTION_FAILED ... hgemm.cu 76`. `--graph-sync-all-devices` and reducing the second segment to layer 56 did not fix it.
- Minimal hgemm-only diagnostic now reproduces the blocker: `debug_cross_device_graph_capture.py --mode ext-hgemm --first-device 2 --second-device 3` captures the first graph and fails during second graph capture with the same `hgemm.cu 76` cuBLAS error. Same-device two-capture works. Reversing device order also fails on the second device. Prewarming both devices before capture does not fix it.
- Dead-end patch attempts already tried and reverted: (1) skipping `cublasSetWorkspace` during stream capture, and (2) switching `hgemm` to an ExLlamaV3-owned per-device cuBLAS handle. Both still failed in the minimal reproducer after rebuild.

The current segment harness is correctness-proven for one segment and for multiple same-device segments, but cross-device graph capture/handoff is blocked by ExLlamaV3 `ext.hgemm` cuBLAS graph capture across devices.

## Recommended next steps

1. Do **not** repeat the simple workspace guard or per-device cuBLAS handle patches; both failed.
2. Use `debug_cross_device_graph_capture.py` as the fast reproducer; do not iterate with full model loads for this blocker.
3. Next lower-level hgemm directions: test alternate cuBLAS math/algorithm settings, cuBLASLt, or a non-cuBLAS matmul path during PyTorch CUDA graph capture.
4. After the hgemm reproducer passes cross-device capture/replay, rerun model-level two-segment capture (`cuda:2` 48-55 → `cuda:3` 56-59).
5. Alternative route if hgemm cannot be fixed quickly: avoid multiple PyTorch CUDAGraph captures containing `ext.hgemm` in one process, or explore the repo's native `Graph` path rather than `torch.cuda.CUDAGraph`.
5. Do not claim speed success until a representative multi-segment/full-step graph passes correctness and improves throughput.

## Useful commands

Segment graph quick command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_segment_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 \
  --segment-start-layer 48 --segment-end-layer 55 \
  --reserve-per-device 0,0,0,0,0,0 --prefill-chunk-size 64 \
  --separate-decode-cache --graph-progress-every 50
```

Same-device two-graph sanity:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_segment_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 \
  --segment-start-layer 48 --segment-end-layer 51 \
  --second-segment-start-layer 52 --second-segment-end-layer 55 \
  --reserve-per-device 0,0,0,0,0,0 --prefill-chunk-size 64 \
  --separate-decode-cache --graph-progress-every 50 --graph-no-replay-sync
```

Cross-device failure reproducer:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_segment_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 3 \
  --segment-start-layer 48 --segment-end-layer 55 \
  --second-segment-start-layer 56 --second-segment-end-layer 59 \
  --reserve-per-device 0,0,0,0,0,0 --prefill-chunk-size 64 \
  --separate-decode-cache --graph-progress-every 1 --graph-cpu-argmax
```

Minimal hgemm cross-device reproducer:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python debug_cross_device_graph_capture.py \
  --first-device 2 --second-device 3 --mode ext-hgemm --m 1 --k 6144 --n 6144
```

Same-device hgemm sanity that should pass:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python debug_cross_device_graph_capture.py \
  --first-device 2 --second-device 2 --mode ext-hgemm --m 1 --k 6144 --n 6144
```

Layer 50 quick sanity with separate graph cache:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 3 \
  --layer-idx 50 --reserve-per-device 0,0,0,0,0,0 \
  --prefill-chunk-size 64 --separate-decode-cache
```

Layer 57 CUDA-argmax failure reproducer:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 3 \
  --layer-idx 57 --reserve-per-device 0,0,0,0,0,0 \
  --prefill-chunk-size 64 --separate-decode-cache --graph-progress-every 1
```

This should still fail by step 2 without `--graph-cpu-argmax` and is now believed to be a harness token-selection issue.

Layer 57 isolated non-reproducer:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python debug_cuda_graph_layer_scope.py \
  --cache-size 512 --prompt-tokens 64 --layer-idx 57 --scope block \
  --reserve-per-device 0,0,0,0,0,0 --prefill-chunk-size 64 \
  --warmups 3 --replays 3 --advance-replay-seqlen
```
