# MiniMax-M3 Triton Sparse Debug Handover

Date: 2026-06-20
Repo: `/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`

## Runtime requirements

For MiniMax-M3 ExLlamaV3 load/bench/debug runs in this repo, use:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5
PYTHONPATH=.
```

For short repros with `--prefill-chunk-size 4096`, use headroom on GPU0:

```bash
--reserve-per-device 4,4,4,4,4,4
```

`--reserve-per-device 0,4,4,4,4,4` OOMed at the 4096-token short repro with chunk 4096 because GPU0 had only ~115 MiB free and needed a 192 MiB activation allocation.

## Current objective

Next session should focus on improving/debugging ExLlama `triton` sparse mode.

Important distinction:

- `dense` is an ExLlama full-attention baseline, not the authoritative MiniMax-M3 sparse-model behavior.
- vLLM and MiniMax MSA references serve MiniMax-M3 sparse layers as sparse-native.
- `triton` is the ExLlama mode closest to vLLM/MSA semantics because it uses sparse prefill + sparse decode.
- However, current ExLlama `triton` decode is slow and produces suspicious repeated tokens at odd 8k.

## Recent relevant commits

```text
97d2f0d Record odd 8k sparse mode comparison
2d3c9eb Align MiniMax sparse config key parsing
b31725b Add dense-matching MiniMax hybrid mode
5fef47a Record short hybrid correctness repro
```

Key code changes from those commits:

1. `bench_minimax_m3_sparse_attention.py`
   - Resets KV cache tensors and MiniMax index side-caches before each mode/repeat so combined mode comparisons are no longer contaminated.
   - Reports token matches/mismatches per prompt target and saves token files per target/mode.
2. `exllamav3/modules/attn.py`
   - Added `minimax_m3_sparse_attention="hybrid_exact"` for dense-output reconciliation.
3. `exllamav3/architecture/minimax_m3.py`
   - Now reads singular config keys `sparse_init_block` / `sparse_local_block`, falling back to old plural names.
   - Actual model config and vLLM use singular keys.

## Runtime modes and meaning

| Mode | Behavior | Meaning |
|---|---|---|
| `dense` | dense prefill + dense decode | ExLlama full-attention baseline |
| `hybrid` | sparse prefill + dense decode | Speed experiment; not full sparse-native |
| `hybrid_exact` | sparse only while top-k covers all visible blocks, otherwise dense prefill; dense decode | Dense-output matching mode |
| `triton` | sparse prefill + sparse decode | Closest to vLLM/MSA sparse semantics, but currently slow/wrong at decode |
| `ref` | PyTorch sparse reference | Too slow for long/8k runs; useful only tiny synthetic/debug cases |

Do **not** treat `hybrid_exact` as sparse-reference correctness. It intentionally falls back to dense when sparse top-k would drop blocks.

## Reference implementation findings

Inspected:

- vLLM: `/mnt/nvme2n1/gallama2/minimaxm3/vllm/vllm/models/minimax_m3/`
- MiniMax MSA: `/mnt/nvme2n1/gallama2/minimaxm3/MSA/`

vLLM MiniMax-M3 sparse layer flow:

```text
qkv + index_q/index_k projection
→ Q/K norm + RoPE
→ insert main K/V cache and index-K side cache
→ run lightning indexer top-k
→ sparse attention over selected blocks
```

vLLM/MSA semantics:

- Sparse layers are sparse-native; there is no dense fallback for official sparse serving.
- Config knobs:
  - `sparse_topk_blocks = 16`
  - `sparse_block_size = 128`
  - `sparse_init_block = 0`
  - `sparse_local_block = 1`
- vLLM main sparse prefill uses SM100 MSA when possible, else Triton.
- vLLM decode path inspected falls back to Triton split-K sparse decode.
- MSA public sparse contract uses `topK` in `{4, 8, 16, 32}` and `blk_kv=128`.
- MSA handles partially used tail pages through logical sequence length (`seqused_k` / `seq_lens`).

Important: ExLlama `triton` is semantically closest to vLLM/MSA, but it is not the same implementation. Our kernels are custom Triton kernels and can be wrong.

## Key benchmark results

### Short-context dense-vs-sparse behavior

Clean combined runs are now reliable after benchmark reset fix.

At `--prefill-chunk-size 4096`, `--reserve-per-device 4,4,4,4,4,4`, `--decode-tokens 1`:

| Target | Actual prefill | Mode | First token | Note |
|---:|---:|---|---:|---|
| 1024 | 1027 | dense | 758 | baseline |
| 1024 | 1027 | hybrid | 758 | matches because 16×128 blocks cover visible context |
| 1024 | 1027 | hybrid_exact | 758 | matches dense |
| 2048 | 2049 | dense | 758 | baseline |
| 2048 | 2049 | hybrid | 194648 | diverges when visible blocks exceed 16 |
| 2048 | 2049 | hybrid_exact | 758 | matches dense by dense fallback |

Conclusion: divergence from dense at ~2049 is expected for sparse-native semantics because top-k no longer covers all blocks. Dense is not the right sparse-reference target.

### Odd 8k / 16-token comparison

Command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 12288 --min-prompt-tokens-list 8193 --decode-tokens 16 \
  --modes dense,hybrid,hybrid_exact,triton \
  --reserve-per-device 4,4,4,4,4,4 --prefill-chunk-size 4096 \
  --warmups 0 --repeats 1 --save-tokens runs/odd8k_modes_16tok
```

Actual prompt details:

- prompt target: 8193
- prompt tokens: 8196
- prefill tokens: 8195
- decode tokens: 16
- cache size: 12288
- chunk size: 4096

Results:

| Mode | Prefill tok/s | Decode tok/s | First 16 tokens | Symptom |
|---|---:|---:|---|---|
| `dense` | 1244.9 | 40.2 | `[194648, 4869, 6196, 1897, 4113, 45, 5130, 200020, 10, 35, 157828, 61075, 92511, 14627, 367, 1207]` | baseline |
| `hybrid` | 1077.1 | 42.9 | `[10, 10859, 26602, 124742, 10, 32, 49, 46, 124742, 10, 32, 49, 46, 124742, 10, 32]` | diverges from dense; sparse prefill + dense decode |
| `hybrid_exact` | 1226.2 | 43.0 | same as dense | dense-matching only |
| `triton` | 1391.4 | 11.0 | `[10, 200020, 10, 176452, 10, 68288, 68288, 68288, 68288, 68288, 68288, 68288, 68288, 68288, 68288, 68288]` | sparse-native mode but bad repetition and slow decode |

Token files:

- `runs/odd8k_modes_16tok_8193_dense.tokens`
- `runs/odd8k_modes_16tok_8193_hybrid.tokens`
- `runs/odd8k_modes_16tok_8193_hybrid_exact.tokens`
- `runs/odd8k_modes_16tok_8193_triton.tokens`

## Current hypothesis for `triton`

`triton` should be closest to vLLM/MSA semantics, but the current result is suspicious because:

- decode is much slower than dense (`11 tok/s` vs `40 tok/s` at 8k)
- output degenerates into repeated `68288`

This could be due to bugs in any of:

- sparse decode indexer top-k
- sparse decode attention kernel
- split-K partial/merge logic
- cache layout mapping from ExLlama pages (`PAGE_SIZE=256`) to sparse blocks (`128`)
- partial/tail block masking
- GQA head mapping
- top-k ordering / forced local block handling
- decode `seq_lens` / `cache_seqlens` handling

Triton is only the kernel framework. Our `triton` mode uses custom kernels; it is not automatically correct because it is written in Triton.

## Suggested next debug plan

Use short/medium contexts first; avoid 64k until correctness is understood.

### 1. Isolate prefill vs decode

Run three-way probes around odd 8k or smaller:

- `hybrid`: sparse prefill + dense decode
- `triton`: sparse prefill + sparse decode
- `index`: dense attention + indexer side cache

If `hybrid` is weird but not repetitive and `triton` repeats, decode is likely the main problem.

Recommended command shape:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 12288 --min-prompt-tokens-list 8193 --decode-tokens 16 \
  --modes hybrid,triton \
  --reserve-per-device 4,4,4,4,4,4 --prefill-chunk-size 4096 \
  --warmups 0 --repeats 1 --save-tokens runs/debug_hybrid_triton_8k
```

### 2. Compare ExLlama top-k to vLLM/MSA on a small reproducible case

Best correctness target is vLLM/MSA sparse, not dense.

Potential approaches:

- Build a tiny synthetic unit test comparing ExLlama indexer top-k to vLLM `index_topk.py` logic.
- Or run vLLM on the same prompt/model and compare generated tokens against ExLlama `triton`.
- If full vLLM model run is hard, compare per-layer top-k on a small batch/context using extracted tensors.

Reference files:

- vLLM indexer: `/mnt/nvme2n1/gallama2/minimaxm3/vllm/vllm/models/minimax_m3/common/ops/index_topk.py`
- vLLM sparse attention: `/mnt/nvme2n1/gallama2/minimaxm3/vllm/vllm/models/minimax_m3/common/ops/sparse_attn.py`
- vLLM sparse layer wrapper: `/mnt/nvme2n1/gallama2/minimaxm3/vllm/vllm/models/minimax_m3/nvidia/model.py`
- MiniMax MSA sparse API: `/mnt/nvme2n1/gallama2/minimaxm3/MSA/python/fmha_sm100/cute/README.md`
- MiniMax MSA CSR helper: `/mnt/nvme2n1/gallama2/minimaxm3/MSA/python/fmha_sm100/cute/sparse_index_utils.py`

### 3. Inspect decode-specific code first

ExLlama likely files:

- `exllamav3/modules/minimax_m3_indexer.py`
- `exllamav3/modules/minimax_m3_indexer_triton.py`
- `exllamav3/modules/minimax_m3_sparse_attn.py`
- `exllamav3/modules/attn.py`

Pay special attention to:

- `minimax_m3_index_decode_torch`
- `minimax_m3_index_decode_triton`
- `_minimax_m3_sparse_decode_kernel`
- `_minimax_m3_sparse_decode_gqa_kernel`
- `_minimax_m3_sparse_decode_gqa_split_kernel`
- `minimax_m3_sparse_attention_decode_triton`

### 4. Use small synthetic tests before full model

Existing tests:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q tests/test_minimax_m3_sparse_attn.py tests/test_minimax_m3_runtime_toggles.py
```

Currently pass. Add targeted decode tests that compare our Triton decode against a simple PyTorch sparse reference for:

- multiple selected blocks
- duplicate local block behavior
- partial final block
- `PAGE_SIZE=256` with sparse block 128 in second half of page
- GQA group size 16
- top-k with `-1` padding

### 5. Do not optimize before correctness

`triton` decode is both slow and suspicious. First make output plausible/match reference sparse behavior, then optimize. Speed-only wins are not useful if output repeats.

## Experiment logging reminder

Per `AGENTS.md`, after every benchmark/correctness run, update `experiment_result.md` with:

- date/time if known
- code state/change
- exact command
- model path and runtime mode(s)
- GPU/device settings and `PYTORCH_CUDA_ALLOC_CONF`
- cache size, prompt/prefill/decode tokens, prefill chunk size
- sparse knobs (`topK`, block size, init/local blocks)
- measured prefill/decode throughput and timing
- correctness symptoms and generated tokens
- conclusion and next action

Do not report speed as successful unless correctness is also recorded.
