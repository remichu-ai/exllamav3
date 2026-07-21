# MiniMax-M3 ExLlamaV3 Optimization Handover

Date: 2026-06-19
Repo: `/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`
Branch: `master`

## Current goal

Optimize MiniMax-M3 sparse attention/indexer support in ExLlamaV3 on a mixed multi-GPU machine:

- RTX PRO 6000 Blackwell
- RTX 5090
- RTX 4090
- RTX 3090 x3

Primary target is practical long-context chat performance.

## Important commits

```text
28513ea Add MiniMax-M3 sparse runtime integration
f31a6a2 Optimize MiniMax-M3 phase 6 performance path
325b82d Optimize MiniMax-M3 sparse GQA kernels
a1e97ec Improve MiniMax-M3 benchmark output and decode indexer
90cf662 Benchmark MiniMax-M3 sustained decode throughput
e2c683a Add MiniMax-M3 hybrid sparse-prefill benchmark mode
3e70b6c Add MiniMax-M3 hybrid sparse prefill runtime mode
```

Untracked directory still exists and was intentionally left untouched:

```text
runs/
```

## Benchmark command

Current benchmark script:

```text
bench_minimax_m3_sparse_attention.py
```

Useful command:

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 20480 \
  --min-prompt-tokens-list 2048,4096,8192,16384 \
  --decode-tokens 64 \
  --warmups 1 \
  --repeats 1 \
  --modes dense,index,triton,hybrid
```

Meaning of modes:

- `dense`: dense attention, indexer disabled
- `index`: dense attention + MiniMax-M3 lightning indexer/top-k enabled
- `triton`: MiniMax-M3 indexer + Triton sparse attention
- `hybrid`: Triton sparse prefill for `seqlen > 1`, dense attention for sustained one-token decode

`--decode-tokens 64` is important. Single-token decode was misleading because it overemphasized warmup/noise and did not represent sustained generation.

## Latest sustained benchmark results

These are the meaningful numbers from 64-token decode:

```text
target 2048 dense:  prefill 1072.0 tok/s, decode 48.6 tok/s
target 2048 index:  prefill 1015.4 tok/s, decode 28.4 tok/s
target 2048 triton: prefill 993.6 tok/s,  decode 26.3 tok/s

target 4096 dense:  prefill 1305.0 tok/s, decode 48.1 tok/s
target 4096 index:  prefill 1215.7 tok/s, decode 28.3 tok/s
target 4096 triton: prefill 1220.9 tok/s, decode 26.1 tok/s

target 8192 dense:  prefill 1364.6 tok/s, decode 44.9 tok/s
target 8192 index:  prefill 1242.6 tok/s, decode 27.5 tok/s
target 8192 triton: prefill 1350.1 tok/s, decode 26.0 tok/s

target 16384 dense:  prefill 1242.3 tok/s, decode 38.3 tok/s
target 16384 index:  prefill 1060.3 tok/s, decode 24.8 tok/s
target 16384 triton: prefill 1332.6 tok/s, decode 25.5 tok/s
target 16384 hybrid: prefill 1343.0 tok/s, decode 43.1 tok/s
```

## Current interpretation

### Hybrid

Hybrid is now the best practical 16K chat mode in the layer-split setup:

```text
16K sustained benchmark, 64 decode tokens:
dense:  prefill 1253.1 tok/s, decode 38.5 tok/s
hybrid: prefill 1343.0 tok/s, decode 43.1 tok/s
```

Runtime toggle:

```python
params["minimax_m3_sparse_attention"] = "hybrid"
```

This runs Triton sparse attention/indexer only for prefill chunks (`seqlen > 1`) and falls back to dense attention for one-token decode without running the MiniMax-M3 indexer.

### Dense

Dense is still the simplest stable default and remains competitive for sustained generation/decode.

### Sparse Triton

Sparse Triton helps long-context prefill, but full sparse decode is still slower than dense in sustained generation.

### Index mode

`index` mode remains useful to isolate lightning-indexer overhead. Earlier 16K results showed index decode around `24.8 tok/s`, so indexer/top-k overhead is still significant for sparse decode.

### KV-outer sparse prefill experiment

Implemented an experimental portable KV-outer prefill mode inspired by the SM100 MSA K→Q schedule:

```python
params["minimax_m3_sparse_attention"] = "hybrid_kv_outer"
```

Behavior: KV-outer Triton sparse prefill for `seqlen > 1`, dense decode for sustained generation. Current implementation builds per-KV-head reverse sorted tiles with Torch ops, then runs Triton partial + merge kernels.

Initial warmed layer-split results:

```text
1027 prefill tokens, chunk 1024:
hybrid:          prefill 824.8 tok/s, decode 58.8 tok/s
hybrid_kv_outer: prefill 1438.0 tok/s, decode 55.0 tok/s

4107 prefill tokens, chunk 4096:
hybrid:          prefill 1053.3 tok/s, decode 48.9 tok/s
hybrid_kv_outer: prefill 1466.0 tok/s, decode 49.0 tok/s
```

`--sparse-kv-outer-block-q 8` was roughly tied/slightly worse at 4K (`1455.6 tok/s`), so keep default `4` for now.

Caveats:

- Warmup includes heavy first-time Triton compilation for the new kernels.
- The reverse-index construction uses Torch sort/bincount/repeat ops; this is good enough to test the idea but may become the next tuning target.
- Peak temporary workspace is per KV head, not all KV heads at once.

Real generation check failed, so do **not** use this mode for serving yet:

```text
4095 prefill tokens, 32 greedy generated tokens, fresh process:
hybrid_kv_outer: prefill ~1986 tok/s, decode ~43.9 tok/s
output tokens: [0, 0, 0, ...]
output text: NUL characters
```

Synthetic correctness tests match the PyTorch sparse reference at real head dimensions and multi-page layouts, so the remaining bug is likely real-model integration / real top-k pattern / layer-split interaction rather than the simple kernel math. Treat `hybrid_kv_outer` as a debugging experiment only.
## What has already been optimized

### 1. Sparse GQA kernels

File:

```text
exllamav3/modules/minimax_m3_sparse_attn.py
```

Added GQA-oriented sparse prefill/decode kernels that process a KV head group together instead of one Q head/tile path.

Impact before sustained benchmark change:

- Sparse prefill improved roughly `470 tok/s -> 900+ tok/s` at 2K.
- Single-token sparse decode improved greatly, but this was later found not representative.

### 2. Decode indexer vectorization

File:

```text
exllamav3/modules/minimax_m3_indexer.py
```

`minimax_m3_index_decode_torch` was changed from a slower block loop to a batched/vectorized Torch implementation per request/token.

This helped one-token decode and still matters for sustained decode, but index mode shows more work remains.

### 3. Benchmark script

File:

```text
bench_minimax_m3_sparse_attention.py
```

Changes:

- Supports `--min-prompt-tokens-list` so one model load can benchmark multiple contexts.
- Prints decode throughput in tok/s.
- Uses `--decode-tokens`, default `64`, to measure sustained generation.
- Supports `hybrid` mode, now backed by the runtime toggle `minimax_m3_sparse_attention="hybrid"`.

## Failed / rejected attempts

These were tested and reverted or not kept:

### 1. Triton cache update kernels

Attempted to replace Python/page-copy cache update with Triton scatter kernels for:

- sparse K/V cache update
- index-K side cache update

Result: slower in layer-split setup due to extra launches and cross-device complications.

Do not reintroduce without profiling and probably fusing with existing kernels.

### 2. 8-warps GQA sparse kernels

Tried `num_warps=8` for GQA sparse dot kernels.

Result: worse prefill on this machine.

Current 4-warps setting was better.

### 3. Runtime valid-topk loop in Triton sparse kernels

Tried looping only over valid non-`-1` top-k entries in GQA sparse kernels.

Result: slower. Static loop over configured `topk_blocks` was faster despite some invalid work.

### 4. Split sparse decode chunks

Tried explicit split decode chunks similar to flash-decoding.

Result: worse at 2K/4K in this setup.

Current direct GQA decode path is better.

### 5. Tensor-parallel benchmark attempt with MoE tensor split

Tried:

```bash
--tensor-p \
--tp-dev-limits attn=4,moe=6,mlp=4,linear=4 \
--tp-backend native \
--moe-tensor-split
```

Result: failed during the 16K benchmark with `Synchronization timeout`, `CPU reduce wait timeout`, and child-process CUDA illegal memory access. Do not use this as a speed recommendation without debugging TP/all-reduce stability first.

## Recommended next optimization work

### Priority 1: profile sustained sparse decode breakdown

Need timings for a 64-token decode loop split into:

1. index-K update
2. index query projection / q-norm if measurable
3. indexer decode scoring
4. top-k selection
5. sparse attention kernel
6. Python/kernel launch overhead

The current benchmark only reports total mode time.

Add optional profiling flags, e.g.:

```text
--profile-decode-components
--profile-layer N
```

Avoid profiling every layer by default because it may distort timings.

### Priority 2: Triton decode indexer kernel

Current decode indexer is vectorized Torch. It is better than the old Python loop but likely still not optimal.

A vLLM-style Triton decode indexer may help:

Reference files in local repo:

```text
/mnt/nvme2n1/gallama2/minimaxm3/vllm/vllm/models/minimax_m3/common/ops/index_topk.py
/mnt/nvme2n1/gallama2/minimaxm3/vllm/vllm/models/minimax_m3/common/ops/sparse_attn.py
```

Caution:

- vLLM assumes sparse block/page size 128.
- ExLlama page size is 256, while sparse block size is 128.
- Existing ExLlama code maps two sparse blocks per ExLlama page.
- Do not blindly copy vLLM kernels.

### Priority 3: hybrid long-prefill + dense decode mode

Completed. Use:

```python
params["minimax_m3_sparse_attention"] = "hybrid"
```

Experimental faster-prefill alternative:

```python
params["minimax_m3_sparse_attention"] = "hybrid_kv_outer"
```

This is currently faster than `hybrid` for warmed 1K/4K prefill in the layer-split setup and keeps dense decode.

This is currently the best practical 16K layer-split mode observed: sparse Triton prefill plus dense sustained decode.

### Priority 4: GPU placement / tensor parallel experiments

Current benchmarks use layer-split with:

```text
--use-per-device 88,28,21,21,21,21
CUDA_VISIBLE_DEVICES=4,0,2,1,3,5
```

Try tensor parallel options already supported by the benchmark:

```bash
--tensor-p \
--tp-dev-limits attn=4,moe=6,mlp=4,linear=4 \
--tp-backend native \
--moe-tensor-split
```

Need compare:

- dense sustained decode
- triton sustained decode
- 16K prefill

### Priority 5: real generation benchmark

The current benchmark repeatedly forwards the same token for `N` decode steps. This measures model execution throughput but not sampler/tokenizer overhead.

For real user experience, add a benchmark that:

- prefill long prompt
- generates 128 or 256 actual sampled/greedy tokens
- updates input token each step
- reports user-visible tok/s

## Current best practical recommendation

For long-context chat, use hybrid mode as the stable recommendation:

```text
minimax_m3_sparse_attention="hybrid"
```

For experimental KV-outer prefill debugging, there is also:

```text
minimax_m3_sparse_attention="hybrid_kv_outer"
```

This is **not usable yet** for generation: warmed prefill is much faster in forward benchmarks, but real greedy generation produced repeated token `0` / NUL text. Keep the stable recommendation on `hybrid` or dense until KV-outer correctness is fixed.

## Test command

Before/after optimization, run:

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_indexer.py \
  tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_runtime_toggles.py
```

Current result:

```text
24 passed
```

## Notes for next agent

- Dense remains the safest baseline. Hybrid is the practical mode for all context lengths.
- 64K/4096 chunked prefill is now fast and practical (`~1373 tok/s` prefill).
- Decode bottleneck is now `~38 tok/s`; this is likely ~50% model/MoE/dequant and ~50% attention.
- TP debugging deferred until non-TP path stops yielding clear wins.