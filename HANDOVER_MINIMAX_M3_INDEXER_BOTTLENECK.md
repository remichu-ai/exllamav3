# Handover: MiniMax-M3 Indexer Bottleneck Investigation

Date: 2026-06-21
Current commit: `b69852b Add MiniMax-M3 indexer profiling`
Repo: `/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`

## Goal

Investigate and optimize the MiniMax-M3 indexer bottleneck. The current evidence says the bottleneck is **not primarily the 128-token MiniMax sparse block vs 256-token ExLlama cache page mapping**. The likely bottlenecks are block scoring and index Q/K projection overhead.

The next session should profile deeper, confirm with targeted microbenchmarks, and propose/implement a focused optimization.

## Required project rules

Read and follow:

- `AGENTS.md`
- `/mnt/nvme2n1/gallama2/minimaxm3/AGENTS.md`
- `.pi/skills/minimax-m3-hf-testing/SKILL.md` if running model inference/benchmarks

Important requirements:

- Always use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for MiniMax-M3 ExLlamaV3 runs.
- Prefer the RTX PRO 6000 Blackwell GPU; verify actual visible device names in logs.
- After every experiment/test/benchmark, update `experiment_result.md`.
- Commit completed code/test/docs changes.
- Do not report speed as success without noting correctness/generation symptoms.

## Current profiling instrumentation

A new benchmark flag exists:

```bash
--indexer-profile
```

It records per-phase CUDA and wall timings inside `Attention.run_minimax_m3_indexer`:

- `project_index_qk`: index Q/K projection, norm, and RoPE
- `update_index_k_cache`: side index-K cache update into the ExLlama paged cache layout
- `score_blocks_triton`: Triton 128-token sparse-block score kernel
- `topk_select_triton`: Triton top-k sparse-block selector
- `decode_indexer_torch` / `decode_indexer_triton`: one-token decode indexer backend

Files changed in commit `b69852b`:

- `exllamav3/modules/attn.py`
- `bench_minimax_m3_sparse_attention.py`
- `experiment_result.md`

Relevant functions/files:

- `exllamav3/modules/attn.py`
  - `Attention.run_minimax_m3_indexer`
  - `Attention.project_minimax_m3_index_qk`
  - `Attention.profile_minimax_m3_indexer_cuda`
- `exllamav3/modules/minimax_m3_indexer.py`
  - `SPARSE_BLOCK_SIZE = 128`
  - `minimax_m3_update_index_k_cache_torch`
  - Torch reference scoring/top-k/decode
- `exllamav3/modules/minimax_m3_indexer_triton.py`
  - `_index_block_score_kernel`
  - `_topk_index_kernel`
  - `minimax_m3_index_score_triton`
  - `minimax_m3_index_topk_triton`
- `exllamav3/modules/minimax_m3_sparse_attn.py`
  - Sparse attention consumes the top-k block IDs.

## How 128-token MiniMax blocks work with 256-token ExLlama pages

ExLlama uses:

```python
PAGE_SIZE = 256
```

MiniMax-M3 sparse indexer uses:

```python
SPARSE_BLOCK_SIZE = 128
```

This works because 128 divides 256 exactly. One ExLlama cache page contains two MiniMax sparse blocks:

```text
ExLlama page 0: tokens 0..255
  MiniMax block 0: tokens 0..127
  MiniMax block 1: tokens 128..255

ExLlama page 1: tokens 256..511
  MiniMax block 2: tokens 256..383
  MiniMax block 3: tokens 384..511
```

The logical sparse block to physical page mapping is:

```python
block_start = sparse_block_idx * sparse_block_size
page_offset = block_start // PAGE_SIZE
page_token_offset = block_start % PAGE_SIZE
physical_page = block_table[batch, page_offset]
```

The sparse block never crosses a page as long as `PAGE_SIZE % sparse_block_size == 0`.

Existing guard in sparse attention:

```python
if sparse_block_size > PAGE_SIZE or PAGE_SIZE % sparse_block_size != 0:
    raise ValueError("sparse_block_size must divide PAGE_SIZE")
```

## Profiling results so far

Logged in `experiment_result.md` under:

```text
2026-06-21 - MiniMax-M3 indexer phase profiling instrumentation and first attribution
```

Model:

```text
/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090
```

Runtime settings:

- `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- Visible devices in logs: RTX PRO 6000 Blackwell, RTX 5090, RTX 4090, RTX 3090, RTX 3090, RTX 3090
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- load mode: layer split
- `--reserve-per-device 4,4,4,4,4,4`
- mode: `index` = dense attention plus MiniMax-M3 indexer/top-k side path
- sparse/indexer knobs: block size 128, top-k 16, init blocks 0, local blocks 1
- prefill chunk size: 2048
- warmup enabled to avoid Triton JIT/autotune pollution in measured repeat

Measured repeat results:

| prompt target | actual prompt / prefill | cache | throughput | `project_index_qk` | `update_index_k_cache` | `score_blocks_triton` | `topk_select_triton` | `decode_indexer_torch` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 2050 / 2049 | 4096 | prefill `1044.2 tok/s`, decode `25.1 tok/s` | `19.26 ms` | `9.03 ms` | `7.69 ms` | `4.08 ms` | `20.54 ms` |
| 8192 | 8196 / 8195 | 12288 | prefill `1057.1 tok/s`, decode `24.4 tok/s` | `57.11 ms` | `22.64 ms` | `63.40 ms` | `16.92 ms` | `10.26 ms` |

Correctness/generation note from these profiling runs:

- Only one decode token was generated: `[758]`.
- No HF/golden correctness comparison was performed for these profiling runs.
- These runs are attribution-only, not correctness validation.

Important profiling caveat:

- The profiler synchronizes before each timed phase in profiling mode.
- This is intentional for cleaner phase attribution.
- Profiled throughput is not production throughput.

## Interpretation so far

The 128-vs-256 page mapping does **not** show up as a distinct bottleneck yet.

Reasons:

- Mapping is simple integer math.
- Each 128-token sparse block is contiguous inside one 256-token page.
- `update_index_k_cache` is nonzero but smaller than projection and scoring at 8k.
- The strongest scaling signal is `score_blocks_triton` growing with visible 128-token block count.

Likely bottleneck ranking at 8k:

1. `score_blocks_triton`: `63.40 ms`
2. `project_index_qk`: `57.11 ms`
3. `update_index_k_cache`: `22.64 ms`
4. `topk_select_triton`: `16.92 ms`

## Commands already run

Validation:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax python -m py_compile \
  exllamav3/modules/attn.py bench_minimax_m3_sparse_attention.py

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q tests/test_minimax_m3_indexer.py
```

Result:

```text
7 passed, 18 warnings in 5.31s
```

2k profile:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens-list 2048 --decode-tokens 1 \
  --modes index --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 1 --indexer-profile
```

8k profile:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 12288 --min-prompt-tokens-list 8192 --decode-tokens 1 \
  --modes index --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 1 --indexer-profile
```

## Suggested next investigation steps

### 1. Confirm phase scaling at longer contexts

Run 16k and maybe 32k if practical:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 20480 --min-prompt-tokens-list 16384 --decode-tokens 1 \
  --modes index --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 1 --indexer-profile
```

Record exact results in `experiment_result.md`.

### 2. Isolate Triton score kernel without full model

Use or create a microbench around:

```python
minimax_m3_index_score_triton(...)
minimax_m3_index_topk_triton(...)
```

Vary:

- query length: 128, 512, 2048
- max seq/context: 2k, 8k, 16k, 32k
- index heads
- index dim
- sparse block size fixed at 128
- page size fixed at 256

Purpose:

- Confirm score kernel cost scales with `q_len * visible_blocks * index_heads * index_dim`.
- Check whether the page lookup/offset arithmetic is measurable by comparing contiguous synthetic layouts if possible.

### 3. Inspect `_index_block_score_kernel`

Current score kernel shape:

- grid: `(ceil(max_query_len / 128), batch * num_index_heads)`
- each program loads 128 queries x 128 keys per block
- loops over all visible 128-token sparse blocks
- computes dot products and max per query/block
- writes score `[num_index_heads, total_q, sparse_block]`

Likely optimization angles:

- Reduce writes or score tensor size if top-k can be kept streaming.
- Fuse scoring and top-k to avoid writing all block scores.
- Specialize common `head_dim` / index dim.
- Improve tiling for long context.
- Reuse K blocks across query tiles more effectively.
- Avoid repeated block-table loads if possible.

### 4. Investigate `project_index_qk`

At 8k, projection/norm/RoPE is nearly as expensive as score kernel.

Questions:

- Is index Q/K projection running on every sparse layer/chunk as expected?
- Are there unnecessary `.contiguous()` or device transfers?
- Can index K be projected/cached in a cheaper place?
- Are norms/RoPE implemented efficiently for this shape?

### 5. Investigate side index-K cache update

`update_index_k_cache` is secondary but nontrivial.

Questions:

- Is the fast contiguous page path hit for chunked prefill?
- Does it fall back to per-page/per-slice scatter unexpectedly?
- Is `block_table` CPU or GPU in profile runs?
- Would a Triton scatter kernel help, or is current Torch assignment adequate?

### 6. Decode indexer

The benchmark default decode indexer backend is still Torch unless overridden. For sparse decode experiments, compare:

```bash
--decode-indexer-backend torch
--decode-indexer-backend triton
```

But note: in stable `hybrid` mode, decode usually stays dense and skips sparse/indexer for `seqlen == 1`.

## Success criteria for next session

A useful next handoff should include:

1. Updated `experiment_result.md` entries for every benchmark/test.
2. Clear attribution of score/projection/cache/top-k at 16k+ or via microbench.
3. A proposed optimization target with evidence.
4. If code changed, validation with at least:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q tests/test_minimax_m3_indexer.py
```

5. For any inference-mode speed claim, include generation/correctness symptoms, not just throughput.
