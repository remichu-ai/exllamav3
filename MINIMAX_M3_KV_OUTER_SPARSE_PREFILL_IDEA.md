# MiniMax-M3 KV-Outer Sparse Prefill Optimization Idea

Date: 2026-06-19

## Context

Current MiniMax-M3 sparse prefill in this ExLlamaV3 fork uses a portable Triton GQA sparse attention path. The practical best mode so far is hybrid:

```python
params["minimax_m3_sparse_attention"] = "hybrid"
```

Hybrid uses sparse Triton attention for prefill chunks and dense attention for one-token decode.

`block_n=96` was tested and did not improve over the current `block_n=64` default, so keep `block_n=64` for now.

The user normally uses 4096-token prefill chunks, so future benchmarking should assume `--prefill-chunk-size 4096` unless explicitly testing chunking.

## Paper insight

MiniMax paper section 4.2 describes why sparse prefill should prefer **KV-outer iteration with query gather** over **Q-outer iteration**.

Definitions for MiniMax-M3:

```text
Hq  = 64
Hkv = 4
G   = Hq / Hkv = 16
dh  = 128
Bk  = 128   # MiniMax sparse KV block size
k   = 16    # selected sparse blocks per query
```

Current ExLlamaV3 sparse prefill is effectively Q-outer:

```text
grid = (query_len, num_kv_heads, batch)
```

Each query row walks its selected top-k KV blocks.

The paper estimates Q-outer arithmetic intensity as:

```text
FLOPs / IO ~= G = 16
```

KV-outer with reverse index/query gather estimates:

```text
FLOPs / IO ~= 2/3 * Bk ~= 85
```

So the algorithmic IO shape can be about 5x better for prefill.

## Relevance to current implementation

This likely explains why the current sparse prefill only slightly beats or matches dense at shorter contexts and only becomes useful at long context.

More `block_n` tuning is probably not the main lever. The meaningful inference-code change is changing sparse prefill iteration order.

## Proposed next inference-code experiment

Add an experimental sparse prefill mode, for example:

```python
params["minimax_m3_sparse_attention"] = "hybrid_kv_outer"
```

or a lower-level toggle:

```python
params["minimax_m3_sparse_prefill_backend"] = "kv_outer"
```

Keep decode dense, same as hybrid. Only replace sparse prefill.

## High-level algorithm

For each sparse attention layer and prefill chunk:

1. Existing indexer produces:

   ```text
   topk[index_head, query, k]
   ```

2. Build a reverse sparse index:

   ```text
   (kv_head, sparse_block_id) -> list/query positions that selected this block
   ```

3. Launch KV-outer sparse attention over tiles like:

   ```text
   (kv_block, kv_head, query_chunk)
   ```

4. For all gathered query positions selecting that KV block:
   - load shared K/V block once
   - gather corresponding Q rows
   - compute partial attention over that KV block
   - write partial output and LSE to preassigned slot buffers

5. Combine partials per query/head using LSE merge:

   ```text
   a = max(LSE_s)
   LSE = a + log(sum_s exp(LSE_s - a))
   O = sum_s exp(LSE_s - LSE) * O_s
   ```

## Important implementation notes

The paper uses advanced mechanisms like TMA, persistent grids, Programmatic Dependent Launch, and scheduler kernels. Do not assume these are portable to RTX 3090 / SM86.

For this project, start with a portable Triton version even if it is less sophisticated:

- no SM100-only dependency
- no Blackwell-only path as mandatory
- keep current Q-outer sparse prefill as fallback
- keep dense fallback
- keep hybrid dense decode

## Workspace caution

A naive full partial buffer is large:

```text
O_buf: [k, N, Hq, dh]
```

For `k=16`, `N=4096`, `Hq=64`, `dh=128`, fp16:

```text
16 * 4096 * 64 * 128 * 2 bytes ~= 1 GiB
```

That is too expensive if allocated per layer or repeatedly.

Possible mitigations:

- process per KV head
- process query chunks
- use reusable workspace
- store only valid reverse-index entries
- cap workspace and fallback to current hybrid if too large

## Why 4096-token chunks matter

The paper mentions splitting hot KV tiles along query dimension into chunks of about:

```text
~2 * k * Bk = 2 * 16 * 128 = 4096 queries
```

This matches the user’s practical prefill chunk size. That may simplify the first scheduler/chunking design.

## Suggested validation plan

Before optimizing deeply:

1. Keep existing tests passing:

   ```bash
   PYTHONPATH=. conda run -n exl_minimax pytest -q \
     tests/test_minimax_m3_indexer.py \
     tests/test_minimax_m3_sparse_attn.py \
     tests/test_minimax_m3_runtime_toggles.py
   ```

2. Add small unit tests for reverse-index construction:
   - repeated hot block selected by many queries
   - invalid `-1` top-k entries
   - local block behavior
   - two sparse blocks per ExLlama page mapping

3. Validate KV-outer output against current reference sparse attention for small prompts where top-k covers all visible blocks.

4. Benchmark prefill/decode forward speed. Note: `bench_minimax_m3_sparse_attention.py` currently reuses the prompt-tail token during decode; it is useful for prefill timing but is **not** a real generation correctness test:

   ```bash
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
   PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
     --cache-size 65536 \
     --min-prompt-tokens-list 8192,64000 \
     --decode-tokens 256 \
     --prefill-chunk-size 4096 \
     --max-chunk-size 4096 \
     --warmups 1 \
     --repeats 1 \
     --modes dense,hybrid,hybrid_kv_outer
   ```

5. Compare:
   - dense
   - current hybrid/Q-outer sparse prefill
   - new hybrid KV-outer sparse prefill

## Initial implementation result

Implemented first portable experimental mode:

```python
params["minimax_m3_sparse_attention"] = "hybrid_kv_outer"
```

Current behavior:

- prefill: KV-outer Triton sparse prefill with Torch-built reverse sorted index tiles
- decode: dense, same as `hybrid`
- fallback modes unchanged: `dense`, `triton`, and `hybrid`
- default KV-outer query tile: `minimax_m3_sparse_kv_outer_block_q = 4`

Verified tests:

```bash
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_indexer.py \
  tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_runtime_toggles.py
# 24 passed
```

Initial warmed benchmark snapshots, six-GPU layer-split, `--prefill-chunk-size 4096`:

```text
prompt 1027 prefill tokens, 1 decode token:
hybrid:          prefill 824.8 tok/s, decode 58.8 tok/s
hybrid_kv_outer: prefill 1438.0 tok/s, decode 55.0 tok/s

prompt 4107 prefill tokens, 16 decode tokens:
hybrid:          prefill 1053.3 tok/s, decode 48.9 tok/s
hybrid_kv_outer: prefill 1466.0 tok/s, decode 49.0 tok/s

block_q=8 at 4107 tokens: 1455.6 tok/s, so keep default block_q=4 for now.
```

Caveat: warmup run includes heavy first-time Triton compilation for the new kernels; compare warmed repeat numbers.

Real generation check failed, so the current implementation is not usable for serving yet:

```text
4095 prefill tokens, 32 greedy generated tokens, fresh process:
hybrid_kv_outer: prefill ~1986 tok/s, decode ~43.9 tok/s
generated tokens: [0, 0, 0, ...]
text: NUL characters
```

Synthetic checks against the PyTorch sparse reference pass at real head dimensions and multi-page layouts, so debug next against real model/top-k/layer-split behavior.

## Current code locations

Main implementation files changed by the first attempt:

```text
exllamav3/modules/minimax_m3_sparse_attn.py
exllamav3/modules/attn.py
bench_minimax_m3_sparse_attention.py
tests/test_minimax_m3_sparse_attn.py
tests/test_minimax_m3_runtime_toggles.py
```

Key new symbols in `exllamav3/modules/minimax_m3_sparse_attn.py`:

```text
_minimax_m3_sparse_prefill_kv_outer_partial_kernel
_minimax_m3_sparse_prefill_kv_outer_merge_kernel
_minimax_m3_build_kv_outer_tiles
minimax_m3_sparse_attention_prefill_kv_outer_triton
```

Runtime mode dispatch in `exllamav3/modules/attn.py`:

```python
params["minimax_m3_sparse_attention"] = "hybrid_kv_outer"
```

Benchmark mode and knobs in `bench_minimax_m3_sparse_attention.py`:

```text
--modes hybrid_kv_outer
--sparse-kv-outer-block-q 4
--sparse-kv-outer-block-d <power_of_two_optional>
```

## Exact real-generation failure reproduction

Use a fresh process. This loop performs actual greedy generation by feeding each generated token back into `model.forward()`. It intentionally does not use `Generator.generate()` because the standard generator path does not currently expose per-run MiniMax sparse-attention params.

```bash
tmp_script=$(mktemp /tmp/minimax_real_gen_kvonly.XXXXXX.py)
cat > "$tmp_script" <<'PY'
import time
import torch
from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.constants import PAGE_SIZE

MODEL_DIR = '/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090'
USE_PER_DEVICE = [88, 28, 21, 21, 21, 21]
CACHE_SIZE = 8192
DECODE_TOKENS = 32
MODE = 'hybrid_kv_outer'

def render_prompt(tokenizer, min_tokens=4096):
    filler = []
    for i in range(1, 10000):
        filler.append(f'Line {i}: MiniMax-M3 real generation benchmark filler text.')
        user = 'Remember this validation code: REAL-GEN-42.\\n' + '\\n'.join(filler) + '\\nQuestion: What code did I ask you to remember? Answer only the code.'
        prompt = tokenizer.hf_render_chat_template([
            {'role': 'system', 'content': 'You are a concise assistant.'},
            {'role': 'user', 'content': user},
        ], add_generation_prompt=True, thinking_mode='disabled')
        ids = tokenizer.encode(prompt, encode_special_tokens=True)
        if ids.shape[-1] >= min_tokens:
            return prompt, ids
    return prompt, ids

def make_params(cache, block_table, cache_seqlens):
    return {
        'attn_mode': 'flash_attn',
        'block_table': block_table,
        'cache': cache,
        'cache_seqlens': cache_seqlens,
        'minimax_m3_sparse_attention': MODE,
    }

config = Config.from_directory(MODEL_DIR)
model = Model.from_config(config)
cache = Cache(model, max_num_tokens=CACHE_SIZE, max_batch_size=1)
print('loading', flush=True)
t0 = time.perf_counter()
model.load(use_per_device=USE_PER_DEVICE, progressbar=True, max_batch_size=1, max_chunk_size=4096)
print(f'loaded {time.perf_counter() - t0:.1f}s', flush=True)
tokenizer = Tokenizer.from_config(config)
_, input_ids = render_prompt(tokenizer, 4096)
input_ids = input_ids[:, : min(input_ids.shape[-1], CACHE_SIZE - DECODE_TOKENS)]
prefill_ids = input_ids[:, :-1]
start_decode_id = input_ids[:, -1:]
block_table = torch.arange(CACHE_SIZE // PAGE_SIZE, dtype=torch.int32).unsqueeze(0)
print('prompt_tokens', input_ids.shape[-1], 'prefill_tokens', prefill_ids.shape[-1], flush=True)

# warmup/compile
model.prefill(prefill_ids, params=make_params(cache, block_table, torch.zeros((1,), dtype=torch.int32)))
model.forward(start_decode_id, params=make_params(cache, block_table, torch.tensor([prefill_ids.shape[-1]], dtype=torch.int32)))
torch.cuda.synchronize()

# measure + generate
start = time.perf_counter()
model.prefill(prefill_ids, params=make_params(cache, block_table, torch.zeros((1,), dtype=torch.int32)))
torch.cuda.synchronize()
prefill_s = time.perf_counter() - start

decode_id = start_decode_id.clone()
generated = []
start = time.perf_counter()
for step in range(DECODE_TOKENS):
    logits = model.forward(decode_id, params=make_params(cache, block_table, torch.tensor([prefill_ids.shape[-1] + step], dtype=torch.int32)))
    decode_id = torch.argmax(logits[:, -1:, :], dim=-1).to(device=decode_id.device, dtype=decode_id.dtype)
    generated.append(decode_id.cpu())
torch.cuda.synchronize()
decode_s = time.perf_counter() - start
gen_tensor = torch.cat(generated, dim=-1)[0]
print('RESULT', MODE, 'prefill_tok_s', round(prefill_ids.shape[-1] / prefill_s, 1), 'decode_tok_s', round(DECODE_TOKENS / decode_s, 1), flush=True)
print('TOKENS', gen_tensor.tolist(), flush=True)
print('TEXT', repr(tokenizer.decode(gen_tensor)), flush=True)
PY
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3 && \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTHONPATH=. conda run -n exl_minimax python "$tmp_script"
rm -f "$tmp_script"
```

Observed failure:

```text
RESULT hybrid_kv_outer prefill_tok_s 1985.6 decode_tok_s 43.9
TOKENS [0, 0, 0, 0, ...]
TEXT '\x00\x00\x00...'
```

Control result from the same style of real greedy loop:

```text
hybrid: prefill ~946 tok/s, decode ~42 tok/s, output correctly contains REAL-GEN-42
```

A separate control forced current hybrid/Q-outer sparse prefill to `block_n=128` and still produced coherent text:

```text
hybrid default64: prefill ~947 tok/s, coherent
hybrid block128:  prefill ~1313 tok/s, coherent
```

Therefore the NUL output is specific to `hybrid_kv_outer`, not simply because it attends over full 128-token sparse blocks.

## Synthetic correctness checks already tried

These checks suggest the basic KV-outer kernel math and page mapping are probably correct:

1. Real head dimensions, one page:

```text
q: [1, 192, 64, 128]
k/v: [1, 192, 4, 128]
topk: block 0 for early queries, blocks 0+1 after token 128
kv_outer vs PyTorch sparse reference: maxerr ~0.00195, mean ~2.7e-05
```

2. Real head dimensions, multi-page shuffled block table:

```text
q_len = 640
block_table = [[2, 0, 3, 1]]
kv_outer vs PyTorch sparse reference: maxerr ~0.00195, mean ~2.1e-05
```

These were run on a single RTX 3090 / SM86 with `CUDA_VISIBLE_DEVICES=1`.

One attempted randomized-topk synthetic test produced all-zero outputs because the synthetic top-k setup was bad/inconclusive. Do not rely on that result.

## Leading debug hypotheses

The next agent should focus on real-model integration, not the paper-level idea.

Most likely areas:

1. **Layer-split / device-local behavior**
   - Unit tests run on one GPU; real failure was six-GPU layer-split.
   - Check whether `topk`, `block_table`, `cache_seqlens`, and K/V cache are on the expected device inside each sparse attention layer.
   - Try real generation on a single GPU or fewer GPUs if the model can fit / with smaller model settings, or add debug asserts/logging per layer/device.

2. **Real top-k pattern edge cases**
   - Real `topk` has 16 slots, forced local block, possible `-1` entries early, arbitrary ordering, and maybe duplicates.
   - Existing synthetic checks did not capture actual real-model `topk` tensors.
   - Capture `params["minimax_m3_topk"][layer_idx]` for one failing prefill and compare KV-outer output vs PyTorch reference/current hybrid for one or a few layers if feasible.

3. **Numerical / merge semantics with duplicate selected blocks**
   - PyTorch reference currently de-duplicates selected blocks via `seen_blocks` in `_gather_sparse_block_tokens`.
   - KV-outer currently writes one partial per top-k slot; if real top-k has duplicate sparse blocks for a query, duplicates are attended multiple times in the merge.
   - This is a high-priority thing to test/fix. A synthetic test with duplicate block ids should compare KV-outer against the PyTorch reference.

4. **Cache overwrite / reuse in real generation script**
   - The real-generation script reuses the same cache object across warmup and measured runs, like existing benchmarks do.
   - Current hybrid works under the same pattern, so this is less likely, but still worth checking by allocating a fresh `Cache` per mode/run.

5. **Partial workspace initialization**
   - `partial_lse` is initialized to `-inf`; `partial_out` is uninitialized but should be ignored wherever LSE is `-inf`.
   - Verify merge masks all invalid/duplicate/unwritten slots correctly for real top-k.

## Recommended next concrete debugging steps

1. Add a unit test where top-k contains duplicate blocks, e.g. `[0, 0, 1, -1, ...]`, and compare KV-outer to PyTorch reference.
2. Add a unit test with real dimensions and 16 top-k slots, including `-1` entries and duplicate local blocks.
3. In real model prefill, add a temporary debug mode to compare one selected layer's KV-outer output against `minimax_m3_sparse_attention_torch` on a short prompt/chunk, using the actual `topk` from the indexer.
4. If duplicate handling is the issue, either:
   - de-duplicate per query before building reverse tiles, or
   - change merge semantics to ignore repeated sparse blocks per query.
5. Only after generation is coherent, optimize reverse-index construction and workspace reuse.

## What not to redo

- Do not spend time on `block_n=96`; it was already tested and did not help.
- Do not replace the stable `hybrid` default until real generation passes.
- Do not make SM100/vLLM MSA kernels mandatory; Ampere / SM86 support is required.
- Do not trust forward prefill speed alone; real greedy generation must produce coherent text.

## Recommendation

The idea remains promising for speed, but the current implementation must be treated as a correctness-debug experiment only. Keep serving on `hybrid` or dense until real generation works.

Do not spend more time on `block_n=96`; keep current `block_n=64` unless later profiling suggests otherwise.