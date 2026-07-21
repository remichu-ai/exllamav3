# MiniMax-M3 KV-Outer Sparse Prefill Handover

Date: 2026-06-19
Repo: `/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`
Current commit at handover: `0195817 Add MiniMax-M3 KV-outer mode and restore hybrid fast path`

## Goal

Continue investigating and improving the experimental MiniMax-M3 KV-outer sparse prefill mode:

```python
params["minimax_m3_sparse_attention"] = "hybrid_kv_outer"
```

The theoretical idea is promising: process sparse prefill by KV block and gather queries that selected that block, instead of processing each query independently. In theory this should reduce repeated K/V loads for hot sparse blocks.

Do **not** replace the stable serving mode yet. Current stable recommendation remains:

```python
params["minimax_m3_sparse_attention"] = "hybrid"
```

## Important project rules

Read `AGENTS.md` first. In short:

- after every experiment, update `experiment_result.md`
- include exact settings, commands, speed, correctness, and conclusion
- commit completed code/test/docs changes; this repo is in working mode and history can be cleaned later
- do not call a speed result successful unless correctness is noted

## Current status summary

### Stable best option

`hybrid` is currently the best stable long-context mode.

It uses:

- sparse Triton prefill for `seqlen > 1`
- dense attention for one-token decode

The recent speed regression was fixed by restoring the sparse prefill default:

```python
if block_n is None:
    block_n = sparse_block_size
```

This re-enables the GQA sparse prefill fast path, whose condition is:

```python
block_dv == head_dim and block_n == sparse_block_size and head_dim >= 16
```

Latest recovered benchmark:

```text
64K benchmark, hybrid, cache-size 65792, prefill chunk 4096:
prefill 1351.7 tok/s, decode 37.6 tok/s
```

### Experimental KV-outer status

`hybrid_kv_outer` currently:

- works for 4k real greedy generation
- fails for 64k real greedy generation
- is not safe for serving

Observed 64k failure:

```text
repeated newline-like output
token pattern: [200020, 10, 200020, 10, ...]
```

At 64k, KV-outer can be faster than dense, but after restoring `hybrid` fast path it is not yet faster than stable `hybrid` in benchmark-style runs.

## Current implementation files

Main files:

```text
exllamav3/modules/minimax_m3_sparse_attn.py
exllamav3/modules/attn.py
bench_minimax_m3_sparse_attention.py
tests/test_minimax_m3_sparse_attn.py
tests/test_minimax_m3_runtime_toggles.py
```

Docs/logs:

```text
AGENTS.md
experiment_result.md
MINIMAX_M3_KV_OUTER_SPARSE_PREFILL_IDEA.md
MINIMAX_M3_OPTIMIZATION_HANDOVER.md
```

Key symbols in `exllamav3/modules/minimax_m3_sparse_attn.py`:

```text
_minimax_m3_sparse_prefill_kv_outer_partial_kernel
_minimax_m3_sparse_prefill_kv_outer_merge_kernel
_minimax_m3_build_kv_outer_tiles
minimax_m3_sparse_attention_prefill_kv_outer_triton
```

Runtime dispatch in `exllamav3/modules/attn.py` routes prefill chunks to KV-outer when:

```python
params["minimax_m3_sparse_attention"] = "hybrid_kv_outer"
```

Decode remains dense because hybrid modes skip sparse attention/indexer when `seqlen == 1`.

## What has already been fixed

Original KV-outer attempt failed even at 4k real generation with NUL tokens.

Two bugs were fixed:

1. Duplicate selected sparse blocks
   - real top-k can contain duplicate sparse block ids for a query
   - reference path de-duplicates selected blocks
   - KV-outer originally merged duplicate blocks and attended to the same K/V block multiple times
   - `_minimax_m3_build_kv_outer_tiles()` now de-duplicates `(query, sparse_block)`

2. Invalid partial output loads
   - `partial_lse` is initialized to `-inf`
   - `partial_out` is uninitialized for invalid slots
   - merge kernel now masks invalid partial slots before loading `partial_out`

Regression tests were added for both cases.

Validation command:

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_indexer.py \
  tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_runtime_toggles.py
```

Latest result:

```text
26 passed
```

## Key measured results

See `experiment_result.md` for full settings and commands. Important excerpts:

### 4k real greedy generation

Settings:

```text
model: /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090
CUDA_VISIBLE_DEVICES=4,0,2,1,3,5
use_per_device=[88, 28, 21, 21, 21, 21]
cache_size=8192
prompt_tokens=4096
prefill_tokens=4095
decode_tokens=32
```

Result:

| mode | prefill tok/s | decode tok/s | correctness |
|---|---:|---:|---|
| dense | 1338.5 | 41.9 | coherent, contains `REAL-GEN-42` |
| hybrid_kv_outer | 1265.6 | 43.7 | coherent, generated tokens identical to dense |

### 64k real greedy generation

Settings:

```text
CUDA_VISIBLE_DEVICES=4,0,2,1,3,5
use_per_device=[88, 28, 21, 21, 21, 21]
cache_size=65536
actual prompt_tokens=64006
prefill_tokens=64005
prefill_chunk_size=4096
decode_tokens=512
```

Result:

| mode | prefill tok/s | decode tok/s | correctness |
|---|---:|---:|---|
| dense | 737.5 | 31.3 | coherent |
| hybrid_kv_outer | 1159.2 | 31.6 | failed: repeated newline-like output |

### 64k benchmark-style run after restoring hybrid fast path

Settings:

```text
cache_size=65792
prompt_target=65536
prefill_tokens=65548
prefill_chunk_size=4096
decode_tokens=64
reserve_per_device=3,2,1,1,1,1
benchmark decode repeats the same token; not real generation correctness
```

Result:

| mode / knob | prefill tok/s | decode tok/s |
|---|---:|---:|
| hybrid default restored `block_n=128` | 1351.7 | 37.6 |
| hybrid_kv_outer default `block_q=4` | 1284.9 | 37.4 |

Interpretation:

- KV-outer is not currently beating stable `hybrid` once `hybrid` is on its GQA fast path
- KV-outer still has theoretical upside, but current portable implementation has overhead from Torch sorting/reverse-index building, partial buffers, and merge kernels

## Why KV-outer is still theoretically interesting

MiniMax-M3 shape:

```text
Hq  = 64
Hkv = 4
G   = Hq / Hkv = 16
dh  = 128
Bk  = 128
k   = 16 selected sparse blocks per query
```

Q-outer prefill roughly has arithmetic intensity:

```text
FLOPs / IO ~= G = 16
```

KV-outer with query gather roughly has:

```text
FLOPs / IO ~= 2/3 * Bk ~= 85
```

So the paper-level algorithmic IO shape can be about 5x better. Current code does not realize this yet because it lacks the paper's production-grade scheduler/TMA/persistent mechanisms and uses portable Torch/Triton pieces.

## Likely next debugging path

The immediate blocker is 64k correctness.

Recommended plan:

1. Run real greedy generation sweep to find the first failing context length:
   - 8k
   - 16k
   - 32k
   - 48k
   - 64k

2. For the first failing context, compare `hybrid` vs `hybrid_kv_outer` chunk-by-chunk:
   - does failure begin after a specific 4096-token chunk?
   - does a short prompt with the same number of chunks fail, or only specific prompt content?

3. Add a debug comparison mode for one layer/chunk:
   - capture actual `topk` from the indexer
   - compare KV-outer output against `minimax_m3_sparse_attention_torch` or current Q-outer `minimax_m3_sparse_attention_prefill_triton`
   - measure max/mean error per layer and chunk

4. Inspect real top-k edge cases at failing chunk:
   - duplicate selected blocks after de-dupe
   - `-1` entries
   - local forced blocks
   - arbitrary ordering
   - page mapping across many ExLlama pages, remembering ExLlama page size is 256 while MiniMax sparse block size is 128

5. If correctness is fixed, optimize:
   - avoid per-KV-head Torch sort overhead if possible
   - reuse workspace
   - reduce partial buffer/merge overhead
   - consider a more fused reverse-index/scheduler kernel

## Specific hypotheses to test

### 1. Chunked-prefill long-context bug

KV-outer works at 4k but fails at 64k. This points to something that appears only after many prefill chunks or high sparse block ids.

Check:

- `cache_seqlens` per chunk
- `block_table` device and shape
- `max_sparse_blocks = block_table.shape[1] * PAGE_SIZE // sparse_block_size`
- physical page mapping for sparse blocks above early pages
- query_global/query_offset math in partial and merge kernels

### 2. Per-layer / device-local issue

Real model uses layer-split across six GPUs. Unit tests are much smaller and often single-device.

Check inside each sparse layer:

- `q.device`, `topk.device`, `block_table.device`, `cache_seqlens.device`
- whether metadata or cached tensors are accidentally reused across devices/chunks

### 3. Numerical merge issue at high context

The merge uses LSE composition across selected sparse blocks. If an invalid/duplicate/unwritten slot remains, output can degrade badly.

Already fixed one invalid-load issue, but long-context may expose another.

Check:

- all rows have at least one finite LSE when expected
- no NaNs/Infs in partial_lse/partial_out/out
- compare LSE and output against reference for actual top-k

### 4. Reverse-index de-dupe slot semantics

Current de-dupe keeps the first `(query, sparse_block)` occurrence, preserving that original top-k slot. This should match reference because duplicate blocks should be attended once, but check whether slot choice matters for merge layout in unexpected ways.

## Useful commands

### Unit/regression tests

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_indexer.py \
  tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_runtime_toggles.py
```

### Stable hybrid 64k speed benchmark

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 65792 \
  --min-prompt-tokens-list 65536 \
  --decode-tokens 64 \
  --warmups 1 \
  --repeats 1 \
  --modes hybrid \
  --reserve-per-device 3,2,1,1,1,1 \
  --max-chunk-size 4096 \
  --prefill-chunk-size 4096
```

Expected current result: about `1350 tok/s` prefill, `37-38 tok/s` decode.

### Compare hybrid and KV-outer speed-only

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 65792 \
  --min-prompt-tokens-list 65536 \
  --decode-tokens 64 \
  --warmups 1 \
  --repeats 1 \
  --modes hybrid,hybrid_kv_outer \
  --reserve-per-device 3,2,1,1,1,1 \
  --max-chunk-size 4096 \
  --prefill-chunk-size 4096
```

Remember: this benchmark repeats the same token in decode and does **not** prove real generation correctness.

## Things not to redo blindly

- Do not set stable `hybrid` default `block_n` back to `64`; it disables the GQA fast path and causes a large prefill regression.
- Do not assume faster prefill means usable generation; KV-outer failed 64k real generation.
- Do not replace stable `hybrid` with `hybrid_kv_outer` until real long-context generation is correct.
- Do not make SM100/Blackwell-specific kernels mandatory; Ampere / SM86 support is required.
- Do not spend time on `block_n=96`; previous notes say it did not help.

## Current recommendation

Use `hybrid` for practical long-context serving/benchmarking.

Continue `hybrid_kv_outer` only as an experimental correctness + scheduler optimization path. The next agent should first find the context/chunk/layer where KV-outer diverges, then optimize only after correctness is established.
