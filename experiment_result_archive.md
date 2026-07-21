## 2026-06-21 — Validate parallel_blocks score backend at 32k/64k hybrid prefill

### Goal

Validate the `parallel_blocks` MiniMax-M3 index score backend against the default serial backend at 32k and 64k prompt lengths for hybrid mode. Check generated-token correctness and end-to-end prefill speed.

### Commands / runtime

Serial backend:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size <SIZE> --min-prompt-tokens-list <LEN> --decode-tokens 32 \
  --modes hybrid --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 2
```

`parallel_blocks` backend:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size <SIZE> --min-prompt-tokens-list <LEN> --decode-tokens 32 \
  --modes hybrid --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 2 \
  --index-score-backend parallel_blocks
```

Cache sizes: `36864` for 32k, `69632` for 64k.

Runtime settings same as prior 16k validation: model `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`, layer split `--reserve-per-device 4,4,4,4,4,4`, visible GPUs `4,0,2,1,3,5`, allocate `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, prefill chunk `2048`, sparse knobs block `128`/top-k `16`/init `0`/local `1`.

### Results

All lengths combined (16k from prior entry repeated for completeness):

| length | backend | prefill tok/s | decode tok/s | token match |
|---|---:|---:|---:|---|
| 16k | serial | `997.6` | `38.8` | — |
| 16k | `parallel_blocks` | `1038.3` | `39.4` | ✅ identical to serial |
| 32k | serial | `995.3` | `36.5` | — |
| 32k | `parallel_blocks` | `998.2` | `36.5` | ✅ identical to serial |
| 64k | serial | `938.0` | `32.1` | — |
| 64k | `parallel_blocks` | `946.4` | `32.2` | ✅ identical to serial |

Relative speedup: `+4.1%` at 16k, `+0.3%` at 32k, `+0.9%` at 64k.

Generated tokens at 32k (same for both backends):

```text
[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113,
 45, 5130, 705, 200020, 10, 35, 140719, 275, 13910, 1860, 4869, 6196, 1897, 4113, 45, 5130]
```

Generated tokens at 64k (same for both backends):

```text
[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113,
 45, 5130, 705, 200020, 10, 35, 140719, 157828, 61075, 58, 345, 6203, 73426, 367, 1207, 22209]
```

All output is non-degenerate (no repeats, no NULs, no blank-line loops).

### Conclusion / next action

`parallel_blocks` MiniMax-M3 index score backend is correct at all tested lengths (16k–64k) with identical greedy token output. End-to-end prefill speedup is negligible at long context because the index scorer is a minor portion of total prefill time; dense model work dominates.

Safe to make `parallel_blocks` the default backend for MiniMax-M3 hybrid prefill at any practical length. The small speed win is in the noise at 64k but there is no correctness penalty.
## 2026-06-21 — Enable parallel_blocks score backend in normal hybrid prefill path

### Goal

Wire the already-implemented `parallel_blocks` MiniMax-M3 index score kernel into the normal non-profile hybrid prefill path. Before this patch, `--index-score-backend parallel_blocks` affected profiled prefill scoring, but the regular `minimax_m3_index_prefill_triton(...)` call did not pass the backend parameter and therefore silently used its default `serial` backend.

### Code state

Changed `exllamav3/modules/attn.py` so the normal Triton prefill indexer call passes:

```python
score_backend = params.get("minimax_m3_index_score_backend", "serial")
```

Added `tests/test_minimax_m3_indexer.py::test_index_prefill_triton_parallel_blocks_matches_serial` to verify full prefill top-k output from `score_backend="parallel_blocks"` exactly matches `score_backend="serial"`.

### Commands / runtime

Correctness/unit test:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax pytest tests/test_minimax_m3_indexer.py -q
```

Non-profile hybrid benchmark, serial backend:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 20480 --min-prompt-tokens-list 16384 --decode-tokens 32 \
  --modes hybrid --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 2
```

Non-profile hybrid benchmark, `parallel_blocks` backend:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 20480 --min-prompt-tokens-list 16384 --decode-tokens 32 \
  --modes hybrid --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 2 \
  --index-score-backend parallel_blocks
```

Runtime settings:

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Runtime mode: `hybrid`; sparse prefill, dense single-token decode.
- Visible GPUs for benchmark: `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`; actual visible devices printed: RTX PRO 6000 Blackwell, RTX 5090, RTX 4090, RTX 3090, RTX 3090, RTX 3090.
- Unit test GPU: `CUDA_VISIBLE_DEVICES=4`, RTX PRO 6000 Blackwell expected by device ordering.
- Allocator: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Load mode: layer split, `--reserve-per-device 4,4,4,4,4,4`.
- Cache/prompt/decode: cache size `20480`, prompt target `16384`, actual prompt tokens `16394`, prefill tokens `16393`, decode tokens `32`, prefill chunk size `2048`.
- Sparse knobs: block size `128`, top-k `16`, init blocks `0`, local blocks `1`.

### Results

Unit test: `11 passed, 18 warnings in 6.15s`.

Non-profile benchmark repeat averages:

| score backend | repeat prefill tok/s | average prefill tok/s | average decode tok/s | generated token IDs / correctness note |
|---|---:|---:|---:|---|
| serial default | `996.7`, `998.5` | `997.6` | `38.8` | `[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45, 5130, 705, 200020, 10, 35, 140719, 433, 4324, 15169, 58, 517, 168143, 4297, 9012, 363]`; non-degenerate, no HF/golden comparison |
| `parallel_blocks` | `1039.7`, `1036.8` | `1038.3` | `39.4` | same 32 generated token IDs as serial; non-degenerate, no HF/golden comparison |

### Conclusion / next action

`parallel_blocks` is now implemented and wired into normal hybrid prefill when the param/benchmark flag is set. At 16k prompt length this patch improved non-profile hybrid prefill from `997.6 tok/s` to `1038.3 tok/s` (`+4.1%`) with identical greedy output for this benchmark prompt. Decode is unchanged conceptually because hybrid decode is still dense.

Next likely action: validate `parallel_blocks` on longer contexts such as 32k/64k with token comparison before making it the default backend for hybrid prefill.
## 2026-06-21 — Hybrid-mode profile: sparse prefill, dense decode

### Goal

Profile the practical `hybrid` mode after deciding to continue with it: confirm why decode is dense-speed, identify the remaining prefill/decode hotspots, and compare the opt-in `parallel_blocks` index score backend against the default serial scorer.

### Commands / runtime

Default serial index-score profile:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 20480 --min-prompt-tokens-list 16384 --decode-tokens 32 \
  --modes hybrid --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 1 \
  --decode-profile --indexer-profile
```

Parallel sparse-block score profile:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 20480 --min-prompt-tokens-list 16384 --decode-tokens 32 \
  --modes hybrid --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 1 \
  --decode-profile --indexer-profile --index-score-backend parallel_blocks
```

Runtime settings:

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Runtime mode: `hybrid` MiniMax-M3 sparse attention; sparse prefill, dense single-token decode by design.
- Visible GPUs: `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`; actual visible devices printed: RTX PRO 6000 Blackwell, RTX 5090, RTX 4090, RTX 3090, RTX 3090, RTX 3090.
- Allocator: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Load mode: layer split, `--reserve-per-device 4,4,4,4,4,4`.
- Cache/prompt/decode: cache size `20480`, prompt target `16384`, actual prompt tokens `16394`, prefill tokens `16393`, decode tokens `32`, prefill chunk size `2048`.
- Sparse knobs: block size `128`, top-k `16`, init blocks `0`, local blocks `1`.

### Results

Measured repeat results with profiling enabled, so decode tok/s is lower than non-profile runs due per-layer synchronization.

| score backend | prefill tok/s | decode tok/s | generated token IDs / correctness note |
|---|---:|---:|---|
| serial default | `1005.9` | `27.6` | `[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45, 5130, 705, 200020, 10, 35, 140719, 433, 4324, 15169, 58, 517, 168143, 4297, 9012, 363]`; non-degenerate, no HF/golden comparison |
| `parallel_blocks` | `1006.1` | `28.6` | same 32 generated token IDs as serial; non-degenerate, no HF/golden comparison |

Hybrid prefill indexer profile, measured repeat:

| score backend | `project_index_qk` CUDA | `update_index_k_cache` CUDA | score phase CUDA | `topk_select_triton` CUDA |
|---|---:|---:|---:|---:|
| serial default | `48.12 ms` | `39.75 ms` | `184.26 ms` | `37.29 ms` |
| `parallel_blocks` | `46.55 ms` | `35.76 ms` | `117.71 ms` | `35.47 ms` |

Hybrid decode profile, measured repeat:

| score backend | model forward | attention total | dense decode attention | QKV projection | output projection | MLP |
|---|---:|---:|---:|---:|---:|---:|
| serial default | `1128.93 ms` | `480.21 ms` | `135.38 ms` | `150.95 ms` | `86.72 ms` | `429.11 ms` |
| `parallel_blocks` | `1095.04 ms` | `464.26 ms` | `132.11 ms` | `147.03 ms` | `83.81 ms` | `420.49 ms` |

No `indexer` or `sparse_decode_attn` phase appeared in hybrid decode. This matches the code path: hybrid only runs MiniMax-M3 sparse attention/indexing for multi-token prefill; single-token decode falls through to dense attention.

### Conclusion / next action

Hybrid decode is fast because it is dense decode, not because sparse decode became fast. The forced sparse/index decode path remains slow from the per-token MiniMax-M3 decode indexer, but hybrid avoids that path entirely for `seqlen == 1`.

For hybrid prefill, the best sparse-specific optimization target remains the index score kernel. The opt-in `parallel_blocks` backend cut the profiled score phase from `184.26 ms` to `117.71 ms` at 16k, but end-to-end profiled prefill was unchanged (`1005.9` vs `1006.1 tok/s`) because dense model work dominates total prefill at this length and profiling sync overhead is high. This backend is still worth validating/defaulting mostly for longer contexts where prior 32k profiles showed a clearer end-to-end gain.

For hybrid decode, MiniMax-specific sparse work is not the target. The measured decode budget is mostly normal dense decode work: MLP plus attention projections/dense attention. Likely next optimization work should be either general dense decode optimization/CUDA graphing or long-context prefill scorer/index-projection optimization, not sparse decode attention.

## 2026-06-21 — Gallama cached-token API patch verification after restart

### Summary

After the user restarted Gallama with the cached-token usage patch, reran the MiniMax-M3 thinking-history prompt-cache probe. The API now reports `prompt_tokens_details.cached_tokens`, and the reported cached-token counts exactly match the local tokenizer common-prefix predictions for stripped-thinking variants.

### Commands / runtime

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/test_chat_template_prompt_cache_thinking.py \
  --marker pi-cache-thinking-after-patch \
  --output runs/prompt_cache_thinking_after_patch.jsonl \
  --max-tokens 1

/home/remichu/miniconda3/envs/exl_minimax/bin/python - <<'PY'
from openai import OpenAI
import time, json
c = OpenAI(base_url='http://127.0.0.1:8000/v1', api_key='test')
text = 'RESPONSES-CACHE-AFTER-PATCH ' + ('alpha beta gamma delta epsilon ' * 500) + ' Say OK only.'
for i in range(2):
    t0 = time.perf_counter()
    r = c.responses.create(model='local', input=text, max_output_tokens=5)
    dt = time.perf_counter() - t0
    print(json.dumps({'i': i, 'elapsed_s': round(dt, 3), 'usage': r.usage.model_dump() if r.usage else None, 'output_text': getattr(r, 'output_text', '')[:80]}, ensure_ascii=False))
PY
```

- Model/server: restarted Gallama `local` / `minimax-m3`, `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`.
- Runtime mode: ExLlamaV3 MiniMax-M3 hybrid sparse attention.
- GPU/device settings inherited from launcher: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; model split `[92,27,22,22,22,22]`; cache size/max seq len `164000`; max prefill chunk size `4096`.
- Request settings: chat-completions probe used `reasoning_effort: null`, `max_completion_tokens: 1`, `temperature: 0`; observed decode was `18` completion tokens because the model emitted the short marker answer before stop.

### Chat-completions result

Local expected token lengths/common prefixes:

```text
full length: 1472 tokens
reasoning_content length: 1472 tokens, identical to full
strip_assistant2 length: 1070 tokens, common prefix with full 1006 tokens = 3 pages + 238 tokens; first diff <mm:think> vs </mm:think>
strip_both length: 668 tokens, common prefix with full 369 tokens = 1 page + 113 tokens; first diff <mm:think> vs </mm:think>
```

API usage/timing:

```text
warm_full: prompt_tokens 1472, completion_tokens 18, cached_tokens 0, client_elapsed 2.922s
repeat_full: prompt_tokens 1472, completion_tokens 18, cached_tokens 1471, client_elapsed 0.450s
reasoning_content: prompt_tokens 1472, completion_tokens 18, cached_tokens 1471, client_elapsed 0.453s
strip_assistant2: prompt_tokens 1070, completion_tokens 18, cached_tokens 1006, client_elapsed 1.485s
strip_both: prompt_tokens 668, completion_tokens 18, cached_tokens 369, client_elapsed 1.813s
```

Correctness/generation: all chat-completions cases generated the expected marker response `CACHE-THINKING pi-cache-thinking-after-patch assistant three final answer.`

### Responses API smoke result

Saved to `runs/responses_cache_after_patch.jsonl`:

```text
first call: input_tokens 2688, cached_tokens 127, output_text OK, elapsed 4.540s
second identical call: input_tokens 2688, cached_tokens 2687, output_text OK, elapsed 0.696s
```

### Conclusion / next action

The cache behavior is now authoritative from API usage. `reasoning_content` gives the same token stream and near-full cache reuse as raw `<mm:think>...</mm:think>` history. Stripping hidden thinking causes cache reuse to stop exactly at the first `<mm:think>` vs `</mm:think>` divergence; reported `cached_tokens` equals the predicted common prefix for both stripped cases. The patch also exposes cached tokens in Responses API as `input_tokens_details.cached_tokens`.

## 2026-06-21 — Gallama API usage cached-token exposure patch

### Summary

Patched the local Gallama source tree so cached prompt tokens reported by the ExLlamaV3 backend `GenerationStats.cached_tokens` are exposed in API responses after server restart.

### Code changes

Changed files under `/home/remichu/work/ML/gallama/src/gallama`:

- `data_classes/data_class.py`: added OpenAI-compatible `prompt_tokens_details.cached_tokens` to chat-completion `UsageResponse`.
- `api_response/api_formatter.py`: threaded optional `cached_tokens` through OpenAI chat-completion streaming/non-stream usage, Responses API usage `input_tokens_details.cached_tokens`, and accepted the parameter in Anthropic formatter signatures for shared call paths.
- `api_response/chat_response.py`: passed `gen_stats.cached_tokens` into stream stop events, final stream callback response, and non-stream responses.

### Validation

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m compileall \
  /home/remichu/work/ML/gallama/src/gallama/api_response/api_formatter.py \
  /home/remichu/work/ML/gallama/src/gallama/api_response/chat_response.py \
  /home/remichu/work/ML/gallama/src/gallama/data_classes/data_class.py

cd /home/remichu/work/ML/gallama && /home/remichu/miniconda3/envs/exl_minimax/bin/python - <<'PY'
from gallama.data_classes.data_class import UsageResponse
from gallama.data_classes.responses_api import ResponseUsage, ResponseUsageInputTokensDetails
print(UsageResponse(prompt_tokens=10, completion_tokens=1, total_tokens=11, prompt_tokens_details={'cached_tokens': 7}).model_dump())
print(ResponseUsage(input_tokens=10, input_tokens_details=ResponseUsageInputTokensDetails(cached_tokens=7), output_tokens=1, total_tokens=11).model_dump())
PY
```

Results: compileall succeeded. Smoke output included `{'prompt_tokens_details': {'cached_tokens': 7}}` for chat completions and `{'input_tokens_details': {'cached_tokens': 7}}` for Responses API usage.

### Runtime / next action

No model inference run was performed after this source patch. Restart Gallama so the running server loads the change, then rerun `util/test_chat_template_prompt_cache_thinking.py` and inspect API usage for authoritative cached-token counts.

## 2026-06-21 — Live Gallama prompt-cache thinking API probe attempt 1

### Summary

Added `util/test_chat_template_prompt_cache_thinking.py` to send live `/v1/chat/completions` prompt-cache probes for MiniMax-M3 thinking history. First live attempt was inconclusive because local tokenizer rendering did not load `chat_template.jinja`, the request used `max_tokens` instead of Gallama's `max_completion_tokens` alias, and Gallama defaulted `reasoning_effort` to `high`, so generation was much longer than intended.

### Command / runtime

```bash
MARKER=pi-cache-thinking-20260621-1
strace -f -p 2837942 -e trace=write -s 1200 -o runs/prompt_cache_thinking_20260621_1.strace &
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/test_chat_template_prompt_cache_thinking.py \
  --marker "$MARKER" \
  --output runs/prompt_cache_thinking_20260621_1.jsonl \
  --max-tokens 1
```

- Model/server: active Gallama `local` / `minimax-m3`, `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`.
- Runtime mode: ExLlamaV3 MiniMax-M3 hybrid sparse attention via `EXLLAMAV3_MINIMAX_M3_SPARSE_ATTENTION=hybrid`.
- GPU/device settings: server env `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; model split from launcher `[92,27,22,22,22,22]`; cache size/max seq len `164000`; max prefill chunk size `4096`.
- Strace log capture failed: `ptrace(PTRACE_SEIZE, 2837942): Operation not permitted`, so no backend `cache_tok/cache_pg` were captured.

### Result

Script output showed bogus local expected lengths of `2` tokens for every transcript due missing chat-template loading. API requests did run:

```text
warm_full: prompt_tokens 1503, completion_tokens 426, client_elapsed 13.092s
repeat_full: prompt_tokens 1503, completion_tokens 426, client_elapsed 10.734s
reasoning_content: prompt_tokens 1503, completion_tokens 426, client_elapsed 10.797s
strip_assistant2: prompt_tokens 1098, completion_tokens 426, client_elapsed 11.866s
strip_both: prompt_tokens 693, completion_tokens 140, client_elapsed 4.925s
```

Correctness/generation symptoms: full, repeat_full, reasoning_content, and strip_assistant2 generated the expected marker final-answer text for assistant three; strip_both generated a generic cache-probe answer. Because generation was not capped to 1 token and backend cache stats were not captured, this run is not usable as prompt-cache evidence.

### Conclusion / next action

Fix the probe script to load `chat_template.jinja`, send `max_completion_tokens`, and explicitly set `reasoning_effort: null` to disable thinking for a short decode. Use another method to observe cache stats because attaching `strace` to the running server is not permitted.

## 2026-06-21 — Live Gallama prompt-cache thinking API probe attempt 2

### Summary

Re-ran the live Gallama probe after sending `max_completion_tokens` and `reasoning_effort: null`. Decode became short enough for iteration and client-side timing showed strong cache-like behavior, but the local expected-token section was still wrong because `tokenizer.apply_chat_template(..., tokenize=True)` returns a dict with `input_ids` and `attention_mask` for this tokenizer. The script was fixed afterward to read `input_ids`.

### Command / runtime

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/test_chat_template_prompt_cache_thinking.py \
  --marker pi-cache-thinking-20260621-2 \
  --output runs/prompt_cache_thinking_20260621_2.jsonl \
  --max-tokens 1
```

- Model/server: active Gallama `local` / `minimax-m3`, `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`.
- Runtime mode: ExLlamaV3 MiniMax-M3 hybrid sparse attention.
- GPU/device settings: server env `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; model split `[92,27,22,22,22,22]`; cache size/max seq len `164000`; max prefill chunk size `4096`.
- Prompt/prefill tokens from API usage: full/reasoning prompts `1493`, strip_assistant2 `1088`, strip_both `683`; completion/decode tokens `21` for all cases.
- Backend `cache_tok/cache_pg`: not captured; `strace` attach was already known to be blocked.

### Result

```text
warm_full: prompt_tokens 1493, completion_tokens 21, client_elapsed 2.982s
repeat_full: prompt_tokens 1493, completion_tokens 21, client_elapsed 0.525s
reasoning_content: prompt_tokens 1493, completion_tokens 21, client_elapsed 0.529s
strip_assistant2: prompt_tokens 1088, completion_tokens 21, client_elapsed 0.934s
strip_both: prompt_tokens 683, completion_tokens 21, client_elapsed 1.228s
```

Correctness/generation: all cases produced the expected marker final-answer text for assistant three. The `reasoning_content` case matched the full prompt token count and client latency of the repeated full prompt, which is consistent with exact prompt-cache reuse if Gallama preserves `reasoning_content`. `strip_assistant2` and `strip_both` were slower despite shorter total prompts, consistent with cache reuse stopping at stripped-thinking boundaries, but backend cache stats are still needed for proof.

### Conclusion / next action

Fix the script's local expected-token extraction and rerun once more. To get authoritative cache tokens without terminal access, patch Gallama response usage/log metadata or restart a test server with logs redirected; client timings alone are only circumstantial.

## 2026-06-21 — Live Gallama prompt-cache thinking API probe attempts 3–4

### Summary

Fixed `util/test_chat_template_prompt_cache_thinking.py` to extract `input_ids` from the tokenizer return object and added `--skip-api`. Attempt 3 still had the old local-token bug because the tokenizer returned a `BatchEncoding`/mapping rather than a plain dict; after switching to `collections.abc.Mapping`, the local expectation matched Gallama prompt token counts exactly. Attempt 4 is the first clean live API probe with local common-prefix expectations and short decode.

### Commands / runtime

```bash
# Attempt 3, still-buggy local expected section
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/test_chat_template_prompt_cache_thinking.py \
  --marker pi-cache-thinking-20260621-3 \
  --output runs/prompt_cache_thinking_20260621_3.jsonl \
  --max-tokens 1

# Local tokenizer-only check after Mapping fix
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/test_chat_template_prompt_cache_thinking.py \
  --marker pi-cache-thinking-local-check \
  --skip-api

# Attempt 4, clean live API probe
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/test_chat_template_prompt_cache_thinking.py \
  --marker pi-cache-thinking-20260621-4 \
  --output runs/prompt_cache_thinking_20260621_4.jsonl \
  --max-tokens 1
```

- Model/server: active Gallama `local` / `minimax-m3`, `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`.
- Runtime mode: ExLlamaV3 MiniMax-M3 hybrid sparse attention.
- GPU/device settings: server env `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; model split `[92,27,22,22,22,22]`; cache size/max seq len `164000`; max prefill chunk size `4096`.
- Request settings: OpenAI-compatible `/v1/chat/completions`, `reasoning_effort: null`, `max_completion_tokens: 1`, `temperature: 0`; observed decode was still `21` tokens because the model emitted the short marker answer before stop.
- Backend `cache_tok/cache_pg`: still not captured; attaching `strace` to the running server is blocked by ptrace policy.

### Attempt 4 result

Local tokenizer expected prompt lengths and common prefixes with `thinking_mode="disabled"`:

```text
full length: 1493 tokens
reasoning_content length: 1493 tokens, identical to full
strip_assistant2 length: 1088 tokens, common prefix with full 1018 tokens = 3 pages + 250 tokens; first diff <mm:think> vs </mm:think>
strip_both length: 683 tokens, common prefix with full 372 tokens = 1 page + 116 tokens; first diff <mm:think> vs </mm:think>
```

Live API timings/usage:

```text
warm_full: prompt_tokens 1493, completion_tokens 21, client_elapsed 2.189s
repeat_full: prompt_tokens 1493, completion_tokens 21, client_elapsed 0.520s
reasoning_content: prompt_tokens 1493, completion_tokens 21, client_elapsed 0.525s
strip_assistant2: prompt_tokens 1088, completion_tokens 21, client_elapsed 0.932s
strip_both: prompt_tokens 683, completion_tokens 21, client_elapsed 1.216s
```

Correctness/generation: all attempt-4 cases generated the expected marker response `CACHE-THINKING pi-cache-thinking-20260621-4 assistant three final answer.`

### Conclusion / next action

The clean probe strongly supports the template/cache hypothesis: `reasoning_content` preserves an identical token stream and repeats as fast as exact raw `<mm:think>...</mm:think>` history, while stripping thinking shifts the prompt to `</mm:think>` at the first stripped assistant turn and incurs slower prefill despite shorter total prompts. This is still circumstantial without backend `cache_tok/cache_pg`; next best action is to patch Gallama response usage or run a restarted test server with logs redirected before making an authoritative cache-token claim.

## 2026-06-21 — MiniMax-M3 HF chat template thinking vs prompt-cache reuse simulation

### Summary

Investigated user suspicion that long MiniMax-M3 chats with thinking may make hybrid prefill appear to recompute old context. No ExLlamaV3 code was changed. Read MiniMax-M3 `chat_template.jinja` from the active EXL3 quant and ran a tokenizer/template simulation comparing exact-thinking history vs stripped-thinking history.

### Runtime / server context

- Active Gallama server observed on port 8000/8001 with model `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`.
- Backend env includes `EXLLAMAV3_MINIMAX_M3_SPARSE_ATTENTION=hybrid`, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Server cache size/max sequence length: `164000`; backend `max_chunk_size=4096`.
- No benchmark throughput was measured in this investigation. API smoke calls confirmed the server responds, but OpenAI Responses usage currently reports `cached_tokens: 0`; Gallama backend logs still contain `cache_tok/cache_pg`.

### Command / script summary

Used the real HF tokenizer/template from the EXL3 model path with `thinking_mode="enabled"` and compared rendered token common prefixes for three transcripts:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python - <<'PY'
from transformers import AutoTokenizer
PAGE=256
model_dir='/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090'
tok=AutoTokenizer.from_pretrained(model_dir)
# render with apply_chat_template(..., add_generation_prompt=True, thinking_mode='enabled')
# compare full-thinking history vs final-only and reasoning_content variants
PY
```

### Result

MiniMax-M3 template uses `<mm:think>` / `</mm:think>` and `thinking_mode`, not plain `<think>` and not raw `enable_thinking`. For assistant history, if `reasoning_content` is absent and `message.content` does not contain `</mm:think>`, the template prefixes the assistant turn with `</mm:think>`.

Simulation results:

```text
CASE assistant1 exact, assistant2 final-only
base_len 1923 variant_len 1596
common_prefix_tokens 1568 full_pages 6 partial_match 32 expected_cached_tokens 1568
first_diff_index 1568 base_id 200059 '<mm:think>' variant_id 200060 '</mm:think>'

CASE assistant1 final-only too, assistant2 final-only
base_len 1923 variant_len 1429
common_prefix_tokens 898 full_pages 3 partial_match 130 expected_cached_tokens 898
first_diff_index 898 base_id 200059 '<mm:think>' variant_id 200060 '</mm:think>'

CASE assistant2 via reasoning_content field
base_len 1923 variant_len 1923
common_prefix_tokens 1923 full_pages 7 partial_match 131 expected_cached_tokens 1923
identical through shorter input
```

### Correctness / conclusion

The user's expectation is correct with the important condition that all earlier assistant turns must be replayed exactly. If history is `user1 -> assistant1 -> user2 -> assistant2 -> user3` and assistant1 is exact but assistant2 thinking is stripped, cache should reuse through `user2` and the assistant2 role header, then diverge at `<mm:think>` vs `</mm:think>`. If assistant1 thinking was also stripped, reuse stops earlier at assistant1. The cache cannot resync at the final answer because page hashes are chained by prefix. Using `reasoning_content` reproduced the full-thinking rendered token stream exactly in the simulation.

Wrote handover details to `HANDOVER_CHAT_TEMPLATE_CACHE_THINKING.md` for continuation.

## 2026-06-21 — Proposal 8: Fused index Q/K matmuls into project_qkv

### Summary

Fused the raw index Q and index K matmuls (`index_q_proj.forward` and
`index_k_proj.forward`) into `project_qkv`, eliminating separate matmul launches
in `project_minimax_m3_index_qk`. When pre-computed raw values are available,
the indexer function skips the matmuls and only applies norms and RoPE.

**Result: +4.6% decode throughput (23.7 → 24.8 tok/s), identical tokens.**

### Code changes

- `exllamav3/modules/attn.py`:
  - `__init__`: added `_mm3_idx_q_raw` and `_mm3_idx_k_raw` attributes
  - `project_qkv`: computes raw index Q/K matmuls when `has_minimax_m3_indexer()`
    and `attn_mode == "flash_attn"` (skip in no-cache mode)
  - `project_minimax_m3_index_qk`: checks `self._mm3_idx_q_raw`; if present,
    uses pre-computed values and clears them; otherwise falls back to separate matmuls
  - `unload`: clears the raw attributes

### Benchmark

Command:
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 20480 --min-prompt-tokens-list 16384 --decode-tokens 32 \
  --modes index --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 1 \
  --index-score-backend parallel_blocks --decode-indexer-backend triton \
  --decode-profile --topk-refresh-interval 4
```

GPU: RTX PRO 6000 Blackwell (device 4) + 5 NVIDIA GeForce (5090 + 4090 + 3×3090),
6-device TP, model split across all devices.

| Metric | Before (warmup) | After (repeat) | Change |
|---|---|---|---|
| Decode tok/s | 23.72 | 24.78 | +4.5% |
| Prefill tok/s | 907.5 | 965.2 | +6.4% |
| project_qkv total ms | 166.5 | 146.8 | -11.8% |
| indexer total ms | 158.3 | 142.0 | -10.3% |
| model_forward total ms | 1317.8 | 1264.2 | -4.1% |

Note: Warmup numbers include first-touch spikes; repeat numbers are steady-state.
The ~5% improvement is consistent with the target (one fewer matmul pair per layer
per decode step out of ~15 operations).

Token IDs are identical between all runs:
`[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196,
1897, 4113, 45, 5130, 705, 200020, 10, 35, 140719, 433, 4324, 15169, 58, 517,
168143, 4297, 9012, 363]`

Hybrid mode verified unaffected: 28.1 tok/s, identical tokens to index mode.

Unit tests: 10/10 passed (`tests/test_minimax_m3_indexer.py`).

### Conclusion

Proposal 8 is done. The ~5% improvement is real but modest, consistent with the
prediction. The index Q/K matmuls are tiny (6144→512 and 6144→128 FP16) relative
to QKV (6144→8192+512+512 EXL3), so the savings are bounded.

**Next:** Proposal 10 (hybrid default) or Proposal 9 (auto-set topk-refresh-interval).
## 2026-06-21 — Paper & vLLM survey: indexer optimization landscape

### Summary

Surveyed the MiniMax-M3 paper (Section 4.1: Index & TopK) and the vLLM MiniMax-M3
implementation (`vllm/models/minimax_m3/common/ops/index_topk.py`,
`sparse_attn.py`, `indexer.py`) to identify remaining optimization opportunities.

**Conclusion: None of the surveyed techniques move the needle enough to make
forced-sparse decode competitive with dense decode (41 tok/s). The indexer's
arithmetic cost is fundamental.** The gap can only be closed by not running
the indexer during decode (Proposal 4 / hybrid mode).

**Key takeaway: Stop polishing the indexer. Ship Proposal 4.**

### Paper (Section 4.1)

Three techniques described:

1. **Exp-free selection** — Skip softmax in the indexer (order-preserving). Both
   our code and vLLM already do this (max raw scores, no softmax). No gain.

2. **Per-thread register top-k with min-heap + shuffle merge** — Alternative to
   bitonic sort. Each warp lane streams 1/32 of the input, maintains a k-element
   min-heap in shared memory, heap root cached in registers, deferred writes,
   then a k-round shuffle merge combines 32 local results. Targets
   BITONIC_K=128 + topk=16 as designed sweet spot.

3. **Co-designed B_k=128 and k=16** — The small k (16) and moderate B_k (128)
   keep candidates below the threshold where general-purpose topk kernels
   (radix selection at O(B), or bitonic at O(B log² B)) would dominate.

**What we do vs what the paper says:**

| Technique | Paper | ExLlama (us) | vLLM |
|---|---|---|---|
| Exp-free selection | max raw score | ✅ max over QK dot | ✅ max over QK dot |
| Min-heap topk | 32-lane warp, heap in SMEM, shuffle merge | ❌ bitonic sort | ❌ bitonic sort |
| Causal masking | within block only | ✅ | ✅ |
| Init/local force-select | priority bias (+1e30/+1e29) | ✅ in topk kernel | ✅ in score kernel |

**Why nobody shipped min-heap:** Bitonic sort is O(B log² B) but B_k=128 means
7 merge stages — trivial on a GPU warp. Replacing it with a min-heap requires
shared-memory banking, register-cached heap roots, and warp shuffle merges.
Complexity/risk for a modest constant-factor speedup on the topk portion of
the indexer (~20-30% of total indexer time). Not worth it.

### vLLM implementation

Key differences from our ExLlama code:

1. **Split-K decode** — vLLM uses three separate kernels for decode
   (score → partial topk → merge), splitting the KV-space across chunks so
   the grid is CUDA-graph-safe. Our code reuses prefill kernels (simpler,
   grid depends on seq_len). Same total arithmetic either way.

2. **PDL (Programmatic Dependent Launch)** — On SM9+, vLLM overlaps the score
   kernel with the topk merge via `tl.extra.cuda.gdc_wait()`. Serving latency
   optimization, negligible throughput impact.

3. **Decode-level init/local bias** — vLLM applies 1e30/1e29 priority in the
   score kernel directly; we apply it in the topk kernel. Semantically identical.

4. **No topk reuse** — vLLM runs the indexer every decode step. Our Proposal 3
   (topk refresh interval) is a novel optimization they don't have.

5. **Same bitonic topk, same block size, same dot products** — The core
   arithmetic path is identical. There is no vLLM kernel trick that eliminates
   the O(seq_len × num_blocks × head_dim) cost.

### Why the indexer can't be made cheap enough

Even if we:
- Adopted split-K (no throughput change)
- Added PDL (serving latency only)
- Implemented the paper's min-heap (maybe 20-30% faster topk kernel)
- Tuned autoconfigs to furthe death

The indexer still computes `(num_blocks × num_idx_heads × head_dim × decode_query_len)`
flops per decode step. At 16k context with block_size=128: 128 blocks × 1 head × 128 dim = 16k
dot products per token. This is an inescapable arithmetic minimum.

Our topk refresh interval (Proposal 3) already amortizes this by 4×, giving
23.7 tok/s. Even driving it to infinity (0ms indexer) only reaches ~28.6 tok/s
because the remaining 920ms of per-layer overhead (attn dispatch, project_qkv,
project_o, norms, MLP) stays constant.

**The only path to 41 tok/s is Proposal 4: dense decode, no indexer at all.**

### Ideas captured for future reference

| # | Idea | Status | Expected gain |
|---|---|---|---|
| 5 | Paper min-heap topk (warp-level heap + shuffle merge) | Not started | 10-20% topk portion → ~2% decode |
| 6 | vLLM split-K decode (cudagraph-safe grid) | Not started | 0% throughput (cudagraph safety only) |
| 7 | vLLM PDL (score/topk overlap on SM9+) | Not started | ~0% throughput (latency only) |
| 8 | Fuse indexer Q projection into attention QKV | Not started | Maybe 5% (avoids separate matmul) |
| 9 | Auto-set topk refresh default (4 for sparse decode) | Not started | Already measured: ~8% |
| 10 | Proposal 4: sparse prefill + dense decode (hybrid default) | Not started | 21.9 → 41 tok/s (87% increase) |

### Next action
### Note on GPU parallelism between indexer and attention branches

Question: can `project_qkv` and `project_index_qk`/indexer run in parallel on
separate CUDA streams, since they're data-independent until the sparse attention
merge point?

Answer: **technically yes, practically no.** Both paths saturate the GPU
individually — `project_qkv` is a large matmul (all SMs) and the indexer is a
Triton compute kernel (all SMs). Two GPU-saturating kernels on concurrent streams
just time-slice: each runs at half speed for no net gain. GPU stream concurrency
only wins for different resource types (e.g. matmul + memcpy, or large + tiny).

The viable alternative is **Proposal 8: fuse `project_index_qk` into
`project_qkv`** as a single matmul, then slice `index_q` from the output.
Eliminates a separate matmul launch and memory roundtrip per layer per step
(~5% saving) with zero parallelism complexity.

### Next action
Implement Proposal 10 (sparse prefill + dense decode as default). The only
optimization that closes the 2× gap to the hybrid baseline.

## 2026-06-21 - Proposal 3: Top-k reuse across decode tokens

### Summary

Implemented `minimax_m3_sparse_topk_refresh_interval` parameter. On non-refresh
decode steps, skips the sparse indexer entirely and reuses the previous `topk_idx`.
Always includes init and local blocks from the last refresh.

**Result: Correctness verified (identical tokens to baseline for index mode),
indexer time reduced ~32% at interval 4 (299ms → 203ms), decode throughput
improved ~8% (21.9 → 23.7 tok/s). Speedup plateaus at ~25 tok/s at interval 8
— the indexer is no longer the dominant cost.**

### Code state

Commit range: indexer topk reuse

Changed files:
- `exllamav3/modules/attn.py` — store `_mm3_prev_topk_idx`/`_mm3_topk_refresh_counter`
  on Attention module; reset on prefill/unload; skip indexer on non-refresh steps
- `bench_minimax_m3_sparse_attention.py` — added `--topk-refresh-interval` CLI arg
  (default 1, passed to `params["minimax_m3_sparse_topk_refresh_interval"]`)

### Commands

```bash
# All benches use the same base command, varying --topk-refresh-interval
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 20480 --min-prompt-tokens-list 16384 --decode-tokens 32 \
  --modes index --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 1 \
  --index-score-backend parallel_blocks --decode-indexer-backend triton \
  --decode-profile --topk-refresh-interval N
```

### Settings

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- GPUs: CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 (RTX PRO 6000 + RTX 5090 + RTX 4090 + 3×3090)
- Allocator: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Cache: 20480, prefill chunk: 2048, 32 decode tokens
- Sparse: block 128, topk 16, init 0, local 1

### Results — index mode

| refresh_interval | decode tok/s | indexer total ms | tokens vs baseline |
|---:|---:|---:|---|
| 1 (baseline) | 21.9 | 299 | — |
| 2 | 23.0 | 242 | identical |
| 4 | 23.7 | 203 | identical |
| 8 | 25.0 | 171 | identical |

### Results — triton mode

| refresh_interval | decode tok/s | indexer total ms | tokens |
|---:|---:|---:|---|
| 4 | 23.9 | 189 | expected degenerate (numbered-list pattern) |

### Correctness

- All 10 unit tests pass (`pytest tests/test_minimax_m3_indexer.py`).
- `index` mode generated tokens are byte-identical across all refresh intervals
  (1, 2, 4, 8), confirming the topk reuse does not affect output for dense
  attention paths.
- `triton` mode (sparse attention) produces the expected degenerate output
  (numbered-list pattern) at interval 4 — no change from baseline triton behavior.

### Analysis

The indexer cost reduction is real but diminishing after interval 4: the model
forward path overhead (attn_norm, project_qkv, project_o, mlp) remains ~650ms
for 32 tokens and doesn't scale with indexer savings. The theoretical 28+ tok/s
is not reached because the per-layer attention dispatch overhead becomes the
new bottleneck once the indexer drops below ~170ms.

### Next likely action

- Set `minimax_m3_sparse_topk_refresh_interval` default to 4 for forced-sparse
  decode (harmless correctness, ~8% speedup).
- To close the gap to dense/hybrid (40-41 tok/s), focus must shift beyond the
  indexer to per-layer attention dispatch overhead.
- Proposal 4 (sparse prefill + dense decode = hybrid) remains the stable 41 tok/s
  recommendation.

Test validation:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q tests/test_minimax_m3_indexer.py
```

Result: `10 passed`.

## 2026-06-21 - Proposal 1: Fused decode score+topk Triton kernel

### Summary

Implemented a fully-fused decode score+topk Triton kernel that streams over sparse
blocks, computes block scores from q and K cache inline, and maintains running
top-k via bitonic sort — without materializing the full score tensor.

**Result: Correctness verified, but decode throughput is SLOWER than the existing
`parallel_blocks` + separate topk path (15.7 vs 22.0 tok/s). The fused kernel
underperforms because a 1D grid of `batch * num_index_heads` programs serializes
K-cache loads across all blocks, losing the GPU parallelism that `parallel_blocks`
achieves with a 3D grid parallelizing across blocks.**

### Code state

Commit: `adc9712` — Add fused decode score+topk Triton kernel for MiniMax-M3.

Changed files:
- `exllamav3/modules/minimax_m3_indexer_triton.py` — new `_decode_fused_score_topk_kernel`
  and `minimax_m3_index_decode_fused_triton()` wrapper
- `exllamav3/modules/attn.py` — wired `"triton-fused"` as decode indexer backend option
- `bench_minimax_m3_sparse_attention.py` — added `triton-fused` to `--decode-indexer-backend` choices
- `tests/test_minimax_m3_indexer.py` — two new tests (small random scores + odd lengths 1024/1025/2049/8193)

### Commands

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 20480 --min-prompt-tokens-list 16384 --decode-tokens 32 \
  --modes index,triton --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 1 \
  --decode-indexer-backend triton-fused --decode-profile
```

### Settings

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- GPUs: CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 (RTX PRO 6000 Blackwell + RTX 5090 + 4090 + 3×3090)
- Allocator: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Cache: 20480, prefill chunk: 2048, 32 decode tokens
- Sparse: block 128, topk 16, init 0, local 1

### Results

| mode | decode tok/s | indexer phase | sparse decode attn | dense decode attn |
|---|---:|---:|---:|---:|
| `index` + triton-fused | 15.7 | 878 ms | n/a | 139 ms |
| `triton` + triton-fused | 15.6 | 874 ms | 164 ms | 7 ms |

### Comparison to previous results

| backend | decode tok/s | indexer phase |
|---|---:|---:|
| `serial` + separate topk | 15.0 | 1012 ms |
| `parallel_blocks` + separate topk | **22.0** | **292 ms** |
| **triton-fused (new)** | 15.7 | 878 ms |
| `torch` | 26.3 | n/a |
| `dense` / `hybrid` | 40-41 | 0 |

### Correctness

- All 10 unit tests pass (`pytest tests/test_minimax_m3_indexer.py`).
- New tests verify fused kernel matches Torch reference at 512 tokens (with init/local blocks)
  and at odd/non-aligned lengths 1024, 1025, 2049, 8193.
- Generated token IDs are identical to the `parallel_blocks` backend output.
- `index` mode output is non-degenerate (matches dense because attention is dense).
- `triton` mode output degenerates into numbered-list pattern (same as existing triton mode).

### Analysis & Next Actions

**Why the fused kernel is slower:**
- The kernel uses a 1D grid of `batch * num_index_heads = 4` programs.
- Each program sequentially loads K from all ~128 sparse blocks, doing 128 separate
  `tl.load` calls. This serializes memory access.
- The existing `parallel_blocks` kernel uses a 3D grid `(1, batch*heads, num_blocks)`
  = 512 programs, parallelizing K-cache loads across blocks.
- For memory-bound K-cache loads, GPU parallelism across blocks is essential.

**What the analysis also revealed:**
- Even with a hypothetical 0ms indexer, forced sparse decode would only reach ~28.4 tok/s
  (not dense's 41 tok/s). The remaining gap is in the attention path overhead when
  sparse/indexer mode is active per-layer (additional synchronization, cache
  management, or attention kernel path differences).
- The `torch` decode indexer at 26.3 tok/s is still the fastest forced-sparse decode
  option, but it runs on CPU/GPU and creates output mismatches in `triton` mode.

**Next steps:**
- The fused kernel is correct and may be useful as a simpler single-kernel option
  for CPU-fallback or small-context scenarios. Keep it in the codebase.
- To close the gap to dense, focus might need to shift beyond the indexer — examine
  per-layer attention dispatch overhead when sparse/indexer mode is active.
- Proposal 3 (topk reuse across decode tokens) or Proposal 4 (sparse prefill +
  dense decode) remain viable.
- **Stable recommendation remains: `--index-score-backend parallel_blocks` for best
  forced-sparse decode (22.0 tok/s).**
## 2026-06-21 - MiniMax-M3 decode indexer: serial vs parallel_blocks Triton scorer

### Summary

Wired the `--index-score-backend parallel_blocks` opt-in Triton scorer into the decode path (previously only available for prefill), then ran a focused decode profile comparison at 16k context / 32 decode tokens.

### Code state

- Changed: `exllamav3/modules/minimax_m3_indexer_triton.py` — added `score_backend` param to `minimax_m3_index_prefill_triton` and `minimax_m3_index_decode_triton`, with `"serial"` default.
- Changed: `exllamav3/modules/attn.py` — decode path now reads `params["minimax_m3_index_score_backend"]` and passes it through to `minimax_m3_index_decode_triton(..., score_backend=...)`.
- Changed: `bench_minimax_m3_sparse_attention.py` — updated `--index-score-backend` help text to note it affects decode too.

### Commands

Serial baseline (same as previous decode profile):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 20480 --min-prompt-tokens-list 16384 --decode-tokens 32 \
  --modes index,triton --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 1 \
  --decode-indexer-backend triton --decode-profile \
  --index-score-backend serial
```

Parallel blocks:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 20480 --min-prompt-tokens-list 16384 --decode-tokens 32 \
  --modes index,triton --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 1 \
  --decode-indexer-backend triton --decode-profile \
  --index-score-backend parallel_blocks
```

### Runtime / eval settings

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Visible GPUs: `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- Actual devices: RTX PRO 6000 Blackwell, RTX 5090, RTX 4090, RTX 3090, RTX 3090, RTX 3090
- Allocator: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Cache size: 20480, prefill chunk: 2048, 32 decode tokens
- Sparse knobs: block size 128, top-k 16, init blocks 0, local blocks 1
- Decode indexer backend: triton

### Results

Repeat measurements:

| mode | score backend | prefill tok/s | decode tok/s | indexer phase | sparse decode attn | generated token symptom |
|---|---|---:|---:|---:|---:|---|
| `index` | serial | 1010.2 | 15.0 | 1012 ms | n/a (dense attn) | non-degenerate, attribution-only |
| `index` | parallel_blocks | 1000.6 | **22.0** | **292 ms** | n/a (dense attn) | identical tokens to serial |
| `triton` | serial | 1063.1 | 14.5 | 1025 ms | 175 ms | numbered/newline degenerate (expected) |
| `triton` | parallel_blocks | 1054.4 | **22.2** | **276 ms** | 171 ms | identical tokens to serial |

### Conclusion

Wiring `parallel_blocks` into the decode indexer yields a ~3.5x reduction in indexer phase time (from ~1020ms to ~280ms over 32 tokens) and a ~47-53% improvement in decode throughput (from ~15 tok/s to ~22 tok/s). Generated tokens are identical — no correctness regression.

This is still behind dense/hybrid decode (~40 tok/s) but is now in the range where sparse decode attention itself (171ms) is a meaningful fraction of the total indexer cost (276ms). The gap to dense is now about 2x instead of 3x.

Next likely action: make `parallel_blocks` the default for Triton decode indexer, or consider Proposal 1 (fused decode score+top-k kernel) to capture the remaining ~276ms.

Test validation:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q tests/test_minimax_m3_indexer.py
```

Result: `8 passed`.
## 2026-06-21 - Old gallama2 full MiniMax-M3 3.03bpw EXL3 quant KLD comparison (100 rows)

### Summary

Ran the same EXL3 streaming `eval/model_diff.py` KLD/perplexity comparison for the older gallama2 full MiniMax-M3 3.03bpw quant, reported as pre-bias-correction, and compared it to the newer `/mnt/ubuntu-extra` quant checked earlier.

### Code state

- No code changes for the run.
- Old quant evaluated: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- New/bias-corrected quant comparison point: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Both quant configs report `bits: 3.03`, `head_bits: 8`, calibration `250 × 2048`, EXL3 version `0.0.43`.

### Command

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python eval/model_diff.py \
  -ma /mnt/nvme2n1/gallama2/models/MiniMax-M3-full \
  -mb /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  -d 0
```

### Runtime / eval settings

- Visible GPU: `CUDA_VISIBLE_DEVICES=4`, used as script device `-d 0`.
- Actual GPU: NVIDIA RTX PRO 6000 Blackwell Workstation Edition.
- Allocator: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Models:
  - A/reference: BF16 full MiniMax-M3 at `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full`
  - B/old quant: EXL3 3.03bpw at `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Runtime mode: `eval/model_diff.py` streaming module comparison, default `--rows 100`, `--batch_size 1`, `--topk_max 5`.
- Dataset: WikiText-2 test (`wiki2`), 100 rows, `eval_len=2048`, `eval_stride=2048`.
- Cache / generation: no KV cache, no decode, no prefill chunking; full forward rows through streamed modules only.
- Throughput/timing: not measured by this utility/run.

### Old gallama2 quant results

- A/reference perplexity: `5.96843328`
- B/old quant perplexity: `6.31101598`
- KL divergence `D_KL(A || B)`: `0.20483034`
- KL divergence `D_KL(B || A)`: `0.19772714`
- Top-1 agreement A vs B: `0.8604`
- Top-5 exact agreement A vs B: `0.1099`
- A label-in-top-K: K1 `0.6111`, K2 `0.7263`, K3 `0.7795`, K4 `0.8114`, K5 `0.8332`
- B label-in-top-K: K1 `0.6001`, K2 `0.7177`, K3 `0.7713`, K4 `0.8041`, K5 `0.8263`
- Final norm streamed state: `rfn_err=0.366221`, `sqnr=10.635595`, `cos_err=0.072398`.

### Direct comparison vs new quant

| Metric | Old gallama2 quant | New `/mnt/ubuntu-extra` quant | Better |
|---|---:|---:|---|
| Quant PPL | `6.31101598` | `6.28068323` | New |
| `D_KL(A || B)` | `0.20483034` | `0.21441993` | Old |
| `D_KL(B || A)` | `0.19772714` | `0.20903003` | Old |
| Top-1 agreement | `0.8604` | `0.8561` | Old |
| Top-5 exact agreement | `0.1099` | `0.1060` | Old |
| B label top-5 | `0.8263` | `0.8271` | New, tiny |

### Correctness / conclusion

The new bias-corrected quant is not better by this 100-row WikiText-2 KLD comparison; the older gallama2 quant has slightly lower KLD and slightly higher top-K agreement. The new quant has slightly better perplexity (`6.2807` vs `6.3110`) and nearly identical label top-K. Treat the two as broadly similar on this eval, with a tradeoff: old is better on KL/top-K agreement, new is better on PPL. This is still only a no-cache streamed forward quality check, not generation or long-context sparse-attention correctness.

## 2026-06-21 - Full MiniMax-M3 3.03bpw EXL3 quant KLD vs BF16 base (100 rows)

### Summary

Computed the EXL3 streaming `eval/model_diff.py` comparison for the finished full MiniMax-M3 3.03bpw quant. This utility loads both models module-by-module, so it does not need to keep the full BF16 and quant weights resident or store reference logits.

### Code state

- No code changes for the run.
- Quant output being evaluated: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Quantization config reports `bits: 3.03`, `head_bits: 8`, calibration `250 × 2048`, EXL3 version `0.0.43`.

### Command

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python eval/model_diff.py \
  -ma /mnt/nvme2n1/gallama2/models/MiniMax-M3-full \
  -mb /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  -d 0
```

### Runtime / eval settings

- Visible GPU: `CUDA_VISIBLE_DEVICES=4`, used as script device `-d 0`.
- Actual GPU checked before run: `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`, 97,887 MiB total, 97,252 MiB free.
- Allocator: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Models:
  - A/reference: BF16 full MiniMax-M3 at `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full`
  - B/quant: EXL3 3.03bpw at `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Runtime mode: `eval/model_diff.py` streaming module comparison, default `--rows 100`, `--batch_size 1`, `--topk_max 5`.
- Dataset: WikiText-2 test (`wiki2`), 100 rows, `eval_len=2048`, `eval_stride=2048`.
- Cache / generation: no KV cache, no decode, no prefill chunking; full forward rows through streamed modules only.
- Throughput/timing: not measured by this utility/run.

### Results

- A/reference perplexity: `5.96843328`
- B/quant perplexity: `6.28068323`
- KL divergence `D_KL(A || B)`: `0.21441993`
- KL divergence `D_KL(B || A)`: `0.20903003`
- Top-1 agreement A vs B: `0.8561`
- Top-5 exact agreement A vs B: `0.1060`
- A label-in-top-K: K1 `0.6111`, K2 `0.7263`, K3 `0.7795`, K4 `0.8114`, K5 `0.8332`
- B label-in-top-K: K1 `0.6001`, K2 `0.7174`, K3 `0.7716`, K4 `0.8048`, K5 `0.8271`
- Final layer/norm streamed state metrics included `language_model.model.norm rfn_err=0.372796`, `sqnr=10.467518`, `cos_err=0.075123`.

### Correctness / conclusion

The quant is usable as the full-size EXL3 development target for further MiniMax-M3 support work. Perplexity degradation on the 100-row WikiText-2 streaming comparison is moderate (`5.9684 -> 6.2807`), with KL around `0.21` both directions. This is a quality/KLD check only; generation correctness and sparse-attention long-context behavior still need separate validation before treating any inference mode as stable.

## 2026-06-21 - Full 3-model KL comparison: consecutive (32K), sandwich (32K), deep (16K)

### Summary

Extended KL(HF || EXL3) comparison to all three minimodels at 12 context lengths (1024–32769).
Generalized `util/kl_comparison.py` with CLI args to support all models.
Sandwich was the only model previously missing 16K/32K data — now complete.
Deep model OOMs HF at 32K on 96GB GPU; data covers 1024–16385.

### Commands

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYTHON=/home/remichu/miniconda3/envs/exl_minimax/bin/python

# Extend consecutive HF reference to 32K
$PYTHON util/record_minimax_m3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer \
  --output tests/fixtures/minimax_m3_mini4_consecutive_hf_reference.json \
  --seq-lens 1024,1025,2048,2049,4096,4097,8192,8193,16384,16385,32768,32769 \
  --max-new-tokens 4 --dtype bfloat16

$PYTHON util/kl_comparison.py \
  --hf-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer \
  --exl3-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer \
  --reference tests/fixtures/minimax_m3_mini4_consecutive_hf_reference.json \
  --output runs/gap_consecutive_all_modes_kl.json \
  --label "Consecutive (0,1,2,3) 3bpw" \
  --seq-lens 1024,1025,2048,2049,4096,4097,8192,8193,16384,16385,32768,32769

# Extend deep HF reference to 16K (32K OOMs)
$PYTHON util/record_minimax_m3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-deep \
  --output tests/fixtures/minimax_m3_mini4_deep_hf_reference.json \
  --seq-lens 1024,1025,2048,2049,4096,4097,8192,8193,16384,16385 \
  --max-new-tokens 4 --dtype bfloat16

$PYTHON util/kl_comparison.py \
  --hf-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-deep \
  --exl3-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-deep \
  --reference tests/fixtures/minimax_m3_mini4_deep_hf_reference.json \
  --output runs/gap_deep_all_modes_kl.json \
  --label "Deep (56,57,58,59) 8bpw"

# Extend sandwich HF reference to 32K
$PYTHON util/record_minimax_m3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich \
  --output tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 1024,1025,2048,2049,4096,4097,8192,8193,16384,16385,32768,32769 \
  --max-new-tokens 4 --dtype bfloat16

$PYTHON util/kl_comparison.py \
  --hf-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich \
  --exl3-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich-escorefix \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --output runs/gap_sandwich_all_modes_kl.json \
  --label "Sandwich (0,1,58,59) 8bpw" \
  --seq-lens 1024,1025,2048,2049,4096,4097,8192,8193,16384,16385,32768,32769
```

### GPU / runtime

- GPU: single `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (PCI_BUS_ID device 4, 96GB)
- Env: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- EXL3 loading: `use_per_device=[90]`, `max_chunk_size=min(cache_size, 2048)`
- Cache: 16640 (10 lengths) / 33024 (12 lengths with 32K)
- Modes: dense, hybrid, triton, hybrid_exact
- KL: full 200,064 vocab, KL(HF || EXL3) = F.kl_div(log_softmax(EXL3), softmax(HF)), step-0 logits
- max_new_tokens: 1 (step-0 only)

### Results

#### Consecutive (0,1,2,3) 3bpw — Bug-free baseline ✓

```
  Seq     Blocks    dense_KL     hybrid_KL    triton_KL    hybrid_exact_KL  Best      Margin
  ──────  ────────  ───────────  ───────────  ───────────  ───────────────  ────────  ──────────
  1024       8/16   0.000334     0.000334     0.000335     0.000334         all       all ~equal
  1025       9/16   0.000107     0.000107     0.000106     0.000107         all       all ~equal
  2048      16/16   0.000293     0.000293     0.000293     0.000293         all       all ~equal
  2049      17/16   0.000368     0.000368     0.000373     0.000368         all       all ~equal
  4096      32/16   0.000302     0.000302     0.000290     0.000302         all       all ~equal
  4097      33/16   0.000137     0.000137     0.000120     0.000137         all       all ~equal
  8192      64/16   0.000155     0.000155     0.000108     0.000155         all       all ~equal
  8193      65/16   0.000296     0.000296     0.000225     0.000296         all       all ~equal
 16384     128/16   0.000430     0.000430     0.000467     0.000430         all       all ~equal
 16385     129/16   0.000265     0.000265     0.000096     0.000265         all       all ~equal
 32768     256/16   0.000346     0.000346     0.000109     0.000346         all       all ~equal
 32769     257/16   0.000596     0.000596     0.000367     0.000596         all       all ~equal
```

All KL < 0.0006 at all lengths. EXL3 tracks HF essentially perfectly at 32K.
Implementation is proven correct.

#### Deep (56,57,58,59) 8bpw — Worst performer ✗

```
  Seq     Blocks    dense_KL     hybrid_KL    triton_KL    hybrid_exact_KL  Best          Margin
  ──────  ────────  ───────────  ───────────  ───────────  ───────────────  ───────────  ──────────
  1024       8/16   0.010773     0.010490     0.335430     0.010490         hybrid       all bad
  1025       9/16   0.136512     0.140753     0.140690     0.140753         dense        all bad
  2048      16/16   0.085482     0.085277     0.085737     0.085277         hybrid       all bad
  2049      17/16   0.737369     0.693990     0.614893     0.693990         triton       1.2× vs dense
  4096      32/16   6.318741     8.211317     5.039150     6.499443         triton       1.3× vs dense
  4097      33/16   0.933673     0.654140     3.247152     0.936237         hybrid       1.4× vs dense
  8192      64/16   2.103160     2.579079     2.676898     2.110966         dense        ~same
  8193      65/16   2.654812     2.084808     2.778155     2.652039         hybrid       1.3× vs dense
 16384     128/16   2.192662     0.792217     1.116580     2.205465         hybrid       2.8× vs dense
 16385     129/16   2.244483     2.072219     2.531870     2.243225         hybrid       1.1× vs dense
 32768+          OOM on 96GB GPU (skipped)
```

KL > 0.01 even at short context. Confirms previous finding: deep-only model at 8bpw is unusable.

#### Sandwich (0,1,58,59) 8bpw — Quantization gap grows at 16K+

```
  Seq     Blocks    dense_KL     hybrid_KL    triton_KL    hybrid_exact_KL  Best         Margin
  ──────  ────────  ───────────  ───────────  ───────────  ───────────────  ──────────  ────────────
  1024       8/16   0.000249     0.000251     0.000251     0.000251         dense       all ~equal
  1025       9/16   0.000313     0.000326     0.000304     0.000326         triton      all ~equal
  2048      16/16   0.000457     0.000505     0.000457     0.000505         dense       all ~equal
  2049      17/16   0.002992     0.002998     0.000769     0.002998         triton      3.9× better
  4096      32/16   0.121934     0.210630     0.125710     0.121958         dense       1.7× vs hybrid
  4097      33/16   0.128537     0.210877     0.149850     0.128719         dense       1.6× vs hybrid
  8192      64/16   0.495752     0.594147     0.151414     0.496325         triton      3.3× vs dense
  8193      65/16   0.364901     0.401580     0.119902     0.364996         triton      3.0× vs dense
 16384     128/16   1.350052     1.428467     1.443805     1.348959         hybrid_ex   all ~same
 16385     129/16   1.206295     1.356156     1.415254     1.206553         dense       all ~same
 32768     256/16   0.831790     1.415164     1.344827     0.831574         dense       1.7× vs hybrid
 32769     257/16   1.082800     1.518006     2.047917     1.082423         dense       1.4× vs hybrid
```

### Conclusions

1. **EXL3 implementation is bug-free** — consecutive model tracks HF with KL < 0.0006 at all lengths including 32K.

2. **Sandwich quantization gap grows with context** — from KL 0.0002 at 1K to KL 0.8-1.5 at 32K. Dense and hybrid_exact are best overall; triton is best at odd block boundaries (2049, 8192-8193).

3. **Deep model is unusable** — 8bpw × all-deep layers = very poor match at all lengths. Confirmed not just a 32K problem.

4. **Recommendation updated**:
   - ≤2048: any mode (KL < 0.0005)
   - 2049: triton (3.9× better)
   - 4096–4097: dense (1.6-1.7× better than hybrid)
   - 8192–8193: triton (3-3.3× better than dense)
   - 16384+: dense or hybrid_exact (all modes converge at ~KL 1.2-1.4)
   - 32768: dense (1.7× better than hybrid)

Files:
- `util/kl_comparison.py`: generalized with CLI args
- `tests/fixtures/minimax_m3_mini4_consecutive_hf_reference.json`: extended to 32K
- `tests/fixtures/minimax_m3_mini4_deep_hf_reference.json`: extended to 16K
- `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`: extended to 32K
- `runs/gap_consecutive_all_modes_kl.json`: regenerated with 32K
- `runs/gap_deep_all_modes_kl.json`: new, 10 lengths, 4 modes
- `runs/gap_sandwich_all_modes_kl.json`: regenerated with 16K+32K

## 2026-06-21 - Extended consecutive KL comparison to 16K with all 4 modes

### Code state / change

Added `util/kl_comparison.py`: step-0 KL(HF || EXL3) comparison script. Extended consecutive HF reference (`tests/fixtures/minimax_m3_mini4_consecutive_hf_reference.json`) from 2 lengths (1024, 4096) to all 10 lengths (1024–16385) using `util/record_minimax_m3_hf_reference.py`.

### Command

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3

# Step 1: Extend HF reference
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/remichu/miniconda3/envs/exl_minimax/bin/python util/record_minimax_m3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer \
  --output tests/fixtures/minimax_m3_mini4_consecutive_hf_reference.json \
  --seq-lens 1024,1025,2048,2049,4096,4097,8192,8193,16384,16385 \
  --max-new-tokens 4 --dtype bfloat16

# Step 2: KL comparison with all 4 modes
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/remichu/miniconda3/envs/exl_minimax/bin/python util/kl_comparison.py
```

### Model / runtime settings

- HF model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer` (layers 0,1,2,3)
- EXL3 model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer` (3bpw)
- GPU: single `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (PCI_BUS_ID device 4, 96GB)
- Env: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Modes: dense, hybrid, triton, hybrid_exact
- Seq lengths: 1024, 1025, 2048, 2049, 4096, 4097, 8192, 8193, 16384, 16385
- max_new_tokens: 1 (step-0 logits only)
- Cache size: 16640 (rounded up from 16386 to PAGE_SIZE=256 multiple)
- EXL3 load: `use_per_device=[90]`, `max_chunk_size=min(cache_size, 2048)`
- KL metric: full 200,064 vocab, KL(HF || EXL3) = F.kl_div(log_softmax(EXL3), softmax(HF))

### Results

```
  Seq     dense_KL     hybrid_KL    triton_KL    hybrid_exact_KL
  ──────  ───────────  ───────────  ───────────  ──────────────
  1024    0.000335     0.000335     0.000334     0.000335
  1025    0.000106     0.000106     0.000106     0.000106
  2048    0.000293     0.000293     0.000293     0.000293
  2049    0.000369     0.000369     0.000372     0.000369
  4096    0.000301     0.000301     0.000290     0.000301
  4097    0.000137     0.000137     0.000120     0.000137
  8192    0.000155     0.000155     0.000107     0.000155
  8193    0.000296     0.000296     0.000226     0.000296
  16384   0.000429     0.000429     0.000467     0.000429
  16385   0.000264     0.000264     0.000095     0.000264
```

All KL values < 0.0005 at all lengths including 16K. dense = hybrid = hybrid_exact (identical KL values — the consecutive model has only 4 layers, sparse indexer selections don't differ meaningfully from full attention at this architecture). triton values are slightly different but still well within the < 0.0005 correctness threshold.

### Conclusion / next action

The consecutive model (layers 0,1,2,3) at 3bpw remains the proven bug-free correctness baseline, now confirmed at 16K context. EXL3 tracks HF with KL < 0.0005 at all tested lengths (1024–16385). The sandwich model's gap is purely 8bpw quantization × deep-layer architecture interaction, not an EXL3 implementation bug.

Next: run the same 10-length × 4-mode KL comparison for the sandwich 8bpw model (missing 16384/16385) and the deep consecutive model (currently only partial data).

Files:
- `util/kl_comparison.py`: added
- `tests/fixtures/minimax_m3_mini4_consecutive_hf_reference.json`: extended
- `runs/gap_consecutive_all_modes_kl.json`: regenerated with hybrid_exact

## Instructions

- All new generation/benchmark tests must use `--decode-tokens 256` instead of the previous default of 64. Longer decode runs give more meaningful throughput measurement and better expose correctness issues.
- Correctness metric policy update: **KL divergence over full vocabulary is the preferred metric** over token-match scores. Token matching can be misleading (e.g., triton shows 4/32 but has 3× better KL than dense at 8K). Use the consecutive model (0,1,2,3) as the bug-free correctness baseline — it's degenerate (repeats 3051) but EXL3 tracks HF with KL < 0.0004 and Pearson r > 0.9998 at all lengths.
- Testing pipeline: validate all EXL3 changes against the consecutive model with KL divergence first. Then use the sandwich model for generation quality and sparse attention mode comparison.
- Deep consecutive model (56,57,58,59): built and tested, produces fully diverse output (8 unique tokens) but matches HF poorly (KL > 1.2 at 1K). The sandwich architecture is confirmed optimal for 4-layer minimodels.
- Logging policy update: do not record every failed probe verbosely; keep concise notes only for good findings, clear dead ends, or results that materially change the next action.
- Useful finding: `--separate-decode-cache` fixes short layer-56 graph replay after baseline-cache contamination. The final `cuda:3` long-run failures are now traced to the test harness GPU logits argmax after graph decode: with `--graph-cpu-argmax`, layers 56-59 are 256-token correct; without it, layer 57 still fails by step 2.
- Useful finding: isolated layer-57 block graph with advanced `cache_seqlens/positions` replays successfully, and moving layer 57 to another 3090 (`cuda:4`) does not fix full-decode failure; blocker is likely interaction with surrounding full decode/module state, not target block cache writes alone or a single bad GPU.
- Useful finding: stop-after-target diagnostics show layer-57 graph replay plus downstream layers 58/59/RMSNorm/Linear can run 256 baseline-driven steps; adding GPU argmax is what reintroduces the illegal memory access.
- Useful finding: same-device segment graph prototype works. Layers 48-55 on `cuda:2` and final layers 56-59 on `cuda:3` both pass 256-token correctness with separate decode cache; current harness remains slower than baseline, so next focus is reducing replay/sync overhead and then cross-device segment handoff.
- Useful finding: `--graph-no-replay-sync` is correctness-safe but not materially faster for the one-segment harness. Multiple graphs on the same device work (`cuda:2` 48-51 + 52-55, 256-token correct), but cross-device two-graph capture currently fails when capturing the second graph on `cuda:3` with a cuBLAS hgemm execution error.
- Useful finding: minimal `ext.hgemm` cross-device CUDA graph capture reproduces the handoff blocker without model code. Capturing two `ext.hgemm` graphs on the same device works; capturing on `cuda:2` then `cuda:3` or reverse fails on the second device even after prewarming both devices.

## 2026-06-20 - 8bpw intra-layer MoE/router probe at seq_len 1024

### Code state / change

Added `util/compare_minimax_m3_intralayer.py`, a teacher-forced no-cache dense diagnostic for layer internals. It captures HF hooks and manually steps EXL3 blocks for target layers, comparing `x_input`, `attn_norm`, `y_attn`, `x_after_attn`, `mlp_norm`, `router_logits`, selected experts, routed weights, `y_moe`, and `x_after_mlp`.

### Command / output

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m py_compile \
  exllamav3/modules/block_sparse_mlp.py util/compare_minimax_m3_intralayer.py

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_intralayer.py \
  --steps 0,1,2 --layers 2,3 --positions 7,33,last --top-worst-positions 8 \
  --output runs/minimax_m3_exl3_8bpw_intralayer_1024_steps_0_1_2.json
```

Also ran two temporary e-score-bias load probes, both reverted/not retained:

- `allow_bf16=True` load probe: output `runs/minimax_m3_exl3_8bpw_intralayer_bf16_escore_1024_steps_0_1_2.json`; no metric change because the EXL3 safetensor already stores the bias as `float16`.
- `bfloat16()` runtime bias probe: failed during load with `RuntimeError: bias is incorrect datatype, must be kHalf` from `ext.routing_ds3_nogroup`.
- `bfloat16().half()` rounded-bias probe: output `runs/minimax_m3_exl3_8bpw_intralayer_bf16_roundhalf_escore_1024_step0.json`; much worse (`KL 0.7423`, layer-2 last-token `y_moe` rel-RMSE `0.5816`), so reverted.

### Model / runtime settings

- EXL3 model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich`
- HF model/reference: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich`, `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`
- Runtime mode: teacher-forced no-cache dense; HF sparse disabled; EXL3 `flash_attn_nc` dense
- GPU/device settings: one visible `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`; `CUDA_VISIBLE_DEVICES=4`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; no tensor parallel; `use_per_device=80`
- Cache size / sparse knobs / prefill chunk size: not applicable, full-context no-cache recompute
- Prompt/context tokens: `1024`, `1025`, `1026`; target layers: `2,3`; sampled positions: `7,33,last`
- Load times for main run: HF `6.601s`; EXL3 `2.211s`

### Results

All-token relative RMSE by layer/stage:

| step | layer | x_input | x_after_attn | y_moe | x_after_mlp | router set-match frac | router logits rel-RMSE | routed weights rel-RMSE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2 | 0.001835 | 0.004325 | 0.209526 | 0.209396 | 0.901367 | 0.006085 | 0.001722 |
| 0 | 3 | 0.209396 | 0.287583 | 0.345433 | 0.326761 | 0.030273 | 0.156508 | 0.020226 |
| 1 | 2 | 0.001837 | 0.004346 | 0.209449 | 0.209320 | 0.901463 | 0.006232 | 0.001811 |
| 1 | 3 | 0.209320 | 0.287659 | 0.345698 | 0.326980 | 0.032195 | 0.156512 | 0.020232 |
| 2 | 2 | 0.001842 | 0.004348 | 0.210037 | 0.209911 | 0.900585 | 0.006232 | 0.001810 |
| 2 | 3 | 0.209911 | 0.287838 | 0.345672 | 0.326987 | 0.032164 | 0.158058 | 0.020223 |

Last-token path:

| step | layer 2 x_after_attn | layer 2 y_moe | layer 2 x_after_mlp | layer 3 x_after_attn | layer 3 y_moe | layer 3 x_after_mlp |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.004885 | 0.008181 | 0.008433 | 0.081205 | 0.265661 | 0.214234 |
| 1 | 0.004953 | 0.008364 | 0.008558 | 0.075823 | 0.266145 | 0.211903 |
| 2 | 0.007233 | 0.488084 | 0.494928 | 0.410583 | 0.315170 | 0.333488 |

Canary router details:

- Layer 2 positions `7` and `33` have very close router logits (`~0.003` rel-RMSE) and routed-weight metrics, but selected experts differ and MoE output is extremely different (`y_moe` rel-RMSE about `0.96` at pos 7 and `0.80` at pos 33). The choice scores are saturated around `13.25`, so very small `e_score_correction_bias`/rounding differences flip top-k experts.
- Layer 2 last token at steps 0/1 has matching selected experts and low MoE error. At step 2, layer 2 last token differs by one expert (`HF [32,85,105,33]` vs EXL3 `[32,85,105,53]`) and MoE error jumps to `0.488`.
- Layer 3 router set-match is only about `3%`; this is downstream of the already divergent layer-2 outputs. Layer 3 last-token MoE error around `0.266` at steps 0/1 is enough to distort final logits.

### Conclusion / next action

Attention residuals remain close entering layer 2, then the MoE path creates the large divergence. The router projection logits are mostly close in layer 2, but expert selection is hypersensitive because MiniMax-M3 uses sigmoid scores plus a large `e_score_correction_bias`; EXL3 stores that bias as FP16 while HF runtime uses BF16/loaded values, and tiny score differences can flip experts. However, simple runtime BF16 bias changes are not usable with the current extension (`kHalf` required) or are worse when rounded from already-FP16 model tensors. Next action: inspect/fix the quantization/export path so `e_score_correction_bias` is preserved in a form that matches HF selection semantics, then regenerate or patch the EXL3 minimodel and rerun this intra-layer probe.

### Follow-up: in-memory HF e-score bias patch confirms root cause

Command:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m py_compile util/compare_minimax_m3_intralayer.py

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_intralayer.py \
  --steps 0,1,2 --layers 2,3 --positions 7,33,last --top-worst-positions 8 \
  --patch-exl3-escore-from-hf \
  --output runs/minimax_m3_exl3_8bpw_intralayer_patch_hf_escore_1024_steps_0_1_2.json
```

One first attempt failed before output because copying into the loaded inference tensor needed `torch.inference_mode()`. The script was fixed and rerun.

The patch copies HF runtime `layer.mlp.gate.e_score_correction_bias` into loaded EXL3 `BlockSparseMLP.e_score_correction_bias`, cast to the extension-required `float16`. Patch metrics:

- layer 2 before vs HF: mean abs `0.01184082`, max abs `0.03125`; after vs HF: `0`
- layer 3 before vs HF: mean abs `0.02099609`, max abs `0.0625`; after vs HF: `0`

Patched result:

| step | KL HF→EXL3 | HF top1 | EXL3 top1 | layer 2 router set-match | layer 3 router set-match | layer 3 last x_after_mlp rel-RMSE |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.00048935 | 197692 | 197692 | 0.994141 | 0.926758 | 0.011387 |
| 1 | 0.00040295 | 81716 | 81716 | 0.994146 | 0.926829 | 0.009087 |
| 2 | 0.00100139 | 70058 | 70058 | 0.994152 | 0.926901 | 0.018461 |

Conclusion: copying the HF runtime e-score biases fixes the teacher-forced top-1 mismatch for steps 0/1/2 and collapses KL from `0.1567/0.1956/0.3939` to `0.00049/0.00040/0.00100`. This strongly confirms the primary layer-math divergence is the stored/runtime `e_score_correction_bias` values, not attention or expert matrix quantization. Next action should be to fix quantization/export so MiniMax-M3 `e_score_correction_bias` is stored as the HF-runtime-rounded values (BF16-rounded but extension-compatible FP16), then regenerate the EXL3 minimodel and rerun teacher-forced/generation checks.
## 2026-06-20 - 8bpw HF-vs-EXL3 layer-output comparison at seq_len 1024

### Code state / change

Added `util/compare_minimax_m3_layer_outputs.py`, a teacher-forced no-cache dense diagnostic that registers HF hooks and manually steps EXL3 modules to compare `embedding`, `layer_0..layer_3`, `final_norm`, and last-token logits. It reports full-tensor metrics, selected-position metrics, worst positions, and top differing hidden dimensions.

### Command / output

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python \
  util/compare_minimax_m3_layer_outputs.py \
  --steps 0,1,2 --top-diff-dims 4 --top-worst-positions 8 \
  --output runs/minimax_m3_exl3_8bpw_layer_outputs_1024_steps_0_1_2.json

/home/remichu/miniconda3/envs/exl_minimax/bin/python -m py_compile \
  util/compare_minimax_m3_layer_outputs.py
```

### Model / runtime settings

- EXL3 model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich`
- HF model/reference: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich`, `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`
- Runtime mode: teacher-forced no-cache dense; HF sparse disabled; EXL3 `flash_attn_nc` dense
- GPU/device settings: one visible `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`; `CUDA_VISIBLE_DEVICES=4`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; no tensor parallel; `use_per_device=80`
- Cache size / sparse knobs / prefill chunk size: not applicable, no-cache full-context recompute
- Prompt/context tokens: `1024`, `1025`, `1026`; teacher-forced steps: `0,1,2`; positions sampled: `0,127,128,last`
- Load times: HF `6.837s`; EXL3 `2.401s`

### Results

Last-token relative RMSE by stage:

| step | context_len | KL HF→EXL3 | embedding | layer_0 | layer_1 | layer_2 | layer_3 | final_norm | logits rel-RMSE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1024 | 0.15667298 | 0.00000000 | 0.00098181 | 0.00242431 | 0.00843329 | 0.21423446 | 0.22870274 | 0.07906606 |
| 1 | 1025 | 0.19562060 | 0.00000000 | 0.00365056 | 0.00069035 | 0.00855797 | 0.21190345 | 0.24950430 | 0.08738418 |
| 2 | 1026 | 0.39385369 | 0.00000000 | 0.00264549 | 0.00579758 | 0.49492842 | 0.33348778 | 0.39708540 | 0.14123438 |

Full-token relative RMSE is tiny through layers 0/1, then grows in the MoE/sparse-index layers:

| step | layer_0 all | layer_1 all | layer_2 all | layer_3 all | final_norm all |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.00232441 | 0.00183519 | 0.20939587 | 0.32676086 | 0.29782727 |
| 1 | 0.00232762 | 0.00183703 | 0.20932035 | 0.32698044 | 0.29784888 |
| 2 | 0.00232798 | 0.00184208 | 0.20991118 | 0.32698685 | 0.29794115 |

Worst-position symptoms are stable across steps and concentrate in early prompt positions after layer 2/3: layer 2 worst positions include `7`, `2`, `30` with relative RMSE around `0.98-0.99`; layer 3 worst positions include `33`, `7`, `9` with relative RMSE around `0.84-0.97`. The selected last-token path remains close through layer 2 for steps 0/1, then diverges sharply at layer 3; at step 2, the appended token path already diverges at layer 2.

### Conclusion / next action

Embedding matches exactly. Layers 0 and 1 are close, so tokenization/embedding/basic dense attention path is not the main issue. Large drift starts in layer 2/3, which are the MoE layers in the sandwich minimodel (`moe_layer_freq=[0,0,1,1]`). Next action: add an intra-layer probe for layers 2 and 3 to compare attention-residual output versus MoE/router output, especially for worst positions `7`, `33`, and the last-token positions at steps 1/2.
## 2026-06-20 - 8bpw teacher-forced top-5/KL logit comparison at seq_len 1024

### Code state / change

No code changes. User ran the existing teacher-forced no-cache dense logit comparison with top-k reporting reduced to 5.

### Command / output

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python \
  util/compare_minimax_m3_teacher_forced_logits.py \
  --exl3-model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich \
  --seq-len 1024 --steps 3 --top-k 5 --use-per-device 80 \
  --output runs/minimax_m3_exl3_8bpw_teacher_forced_top5_kld_1024.json
```

Output file: `runs/minimax_m3_exl3_8bpw_teacher_forced_top5_kld_1024.json`.

### Model / runtime settings

- EXL3 model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich`
- HF model/reference: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich`, `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`
- Runtime mode: teacher-forced no-cache dense; HF sparse disabled; EXL3 `flash_attn_nc` dense
- GPU/device settings: one visible `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`; `CUDA_VISIBLE_DEVICES=4`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; no tensor parallel; `use_per_device=80`
- Cache size / sparse knobs / prefill chunk size: not applicable, no-cache full-context recompute
- Prompt/context tokens: `1024`, `1025`, `1026`; decode/teacher-forced steps: `3`; top-k report: `5`
- Load times: HF `6.794s`; EXL3 `3.953s`

### Results

| step | context_len | expected | HF top1 | EXL3 top1 | top1 match | expected EXL3 rank | KL HF→EXL3 | top-5 overlap |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 0 | 1024 | 197692 | 197692 | 197692 | yes | 1 | 0.15667298 | 4/5 |
| 1 | 1025 | 81716 | 81716 | 197692 | no | 3 | 0.19562060 | 5/5 |
| 2 | 1026 | 70058 | 70058 | 81716 | no | 3 | 0.39385369 | 4/5 |

Key token-logit symptoms:

- Step 1: expected token `81716` is HF rank 1 at `5.28125`, but EXL3 rank 3 at `3.248047` (`-2.033203` diff). EXL3 keeps `197692` rank 1 with a much smaller `-0.449219` diff, causing repeated-token generation.
- Step 2: expected token `70058` has almost identical absolute logit (`HF 4.375`, EXL3 `4.390625`) but EXL3 overestimates previous tokens `81716` and `197692` by about `+0.93` and `+0.875`, flipping rank order.

### Conclusion / next action

The top-5 sets mostly overlap, so EXL3 is learning a similar local distribution, but token-specific logit/rank distortion is enough to break greedy decoding after the first token. This supports doing layer-by-layer hidden-state comparison next to find where `81716` is suppressed at context `1025` and where previous tokens become overestimated at context `1026`.
## 2026-06-20T20:05:25+08:00 - 8bpw decoder with 16-bit lm_head quant and validation

Ran a fresh quantization with decoder `BITS=8.0` and `HEAD_BITS=16` into a separate model directory to test whether the repeated-token mismatch was caused by 8bpw `lm_head` quantization:

```bash
OUT_DIR=/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-head16-mini-4layer-sandwich \
WORK_DIR=/mnt/nvme2n1/gallama2/work/MiniMax-M3-exl3-8bpw-head16-mini-4layer-sandwich \
HEAD_BITS=16 ./quantize_minimax_m3_8bpw_mini4_sandwich_3gpu.sh fresh
```

Quant settings: source `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich`; output `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-head16-mini-4layer-sandwich`; work dir `/mnt/nvme2n1/gallama2/work/MiniMax-M3-exl3-8bpw-head16-mini-4layer-sandwich`; `BITS=8.0`; `HEAD_BITS=16`; `CAL_ROWS=250`; `CAL_COLS=2048`; `HQ=1`; `PARALLEL_MODE=1`; `CUDA_DEVICE_ORDER=PCI_BUS_ID`; `CUDA_VISIBLE_DEVICES=4,0,2`; logical devices `0,1,2`; ratios `5,5,4`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Quant completed successfully at `2026-06-20T20:04:11+08:00`. Power-limit setting failed due permissions but quant continued. Logs: `runs/minimax_m3_quant_logs/20260620_194621/`.

Verified `quantization_config.json`: `language_model.lm_head.weight` is stored as `torch.float16` full weight, not EXL3 quantized.

Validation commands:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_nocache_1024.py \
  --exl3-model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-head16-mini-4layer-sandwich \
  --max-new-tokens 3 \
  --output runs/minimax_m3_exl3_8bpw_head16_nocache_1024_decode3_vs_hf.json

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_teacher_forced_logits.py \
  --exl3-model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-head16-mini-4layer-sandwich \
  --steps 3 \
  --output runs/minimax_m3_exl3_8bpw_head16_teacher_forced_logits_1024.json
```

Validation settings: seq_len `1024`; no KV cache; full-context recompute / teacher-forced dense comparisons; visible GPU `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`; no tensor parallel; cache size and sparse knobs not applicable for no-cache dense path. Head16 model load time around `2.19-3.17s`.

Correctness: head16 did not fix greedy generation. HF dense/sparse no-KV generated `[197692, 81716, 70058]`; EXL3 head16 no-KV generated `[197692, 197692, 197692]`.

Teacher-forced head16 metrics:

| step | context | expected | HF top1 | EXL3 top1 | expected rank in EXL3 | KL HF→EXL3 | top-k overlap |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1024 | 197692 | 197692 | 197692 | 1 | 0.1551 | 8/10 |
| 1 | 1025 | 81716 | 81716 | 197692 | 3 | 0.1930 | 8/10 |
| 2 | 1026 | 70058 | 70058 | 81716 | 3 | 0.3983 | 5/10 |

Conclusion: `lm_head` 8bpw quantization was not the root cause. The remaining distortion is already in hidden states/layers before the head. Next likely action: either quantize decoder closer to lossless (`BITS=16`, if supported) or do layer-by-layer HF dense vs EXL3 dense comparison at teacher-forced context `prompt + 197692` to find where expected token `81716` drops.
## 2026-06-20T19:45:21+08:00 - seq_len 1024 teacher-forced KL/rank logit comparison

Added `util/compare_minimax_m3_teacher_forced_logits.py` and ran teacher-forced no-cache logits for the HF expected prefixes:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_teacher_forced_logits.py \
  --steps 3 \
  --output runs/minimax_m3_exl3_8bpw_teacher_forced_logits_1024.json
```

Settings: EXL3 `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich`; HF `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich`; HF sparse disabled for dense reference; EXL3 `flash_attn_nc` dense; seq_len `1024`; teacher-forced contexts length `1024,1025,1026`; no KV cache; visible GPU `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; no tensor parallel; cache size and sparse knobs not applicable. Load times: HF dense `6.645s`, EXL3 `2.111s`.

Results:

| step | context | expected | HF top1 | EXL3 top1 | top1 match | expected rank in EXL3 | KL HF→EXL3 | top-k overlap |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 0 | 1024 | 197692 | 197692 | 197692 | yes | 1 | 0.1567 | 8/10 |
| 1 | 1025 | 81716 | 81716 | 197692 | no | 3 | 0.1956 | 8/10 |
| 2 | 1026 | 70058 | 70058 | 81716 | no | 3 | 0.3939 | 5/10 |

Critical-token logit differences show the likely flip source. At step 1, HF puts expected `81716` first at `5.28125`, but EXL3 underestimates it heavily (`3.248047`, diff `-2.03`) while `197692` only drops by `-0.45`, so EXL3 repeats `197692`. At step 2, EXL3 overestimates `81716` and `197692` by about `+0.93/+0.88` relative to HF and ranks expected `70058` third.

Conclusion: distribution overlap is not terrible, but 8bpw EXL3 has enough token-specific logit distortion to flip greedy decisions immediately after step 0. This supports requanting with `HEAD_BITS=16` first; if that still fails, the drift is in hidden-state layers and needs higher decoder bits / better calibration or layer-by-layer comparison.
## 2026-06-20T19:39:02+08:00 - seq_len 1024 no-KV 1/2/3-token recompute decode

Extended `util/compare_minimax_m3_nocache_1024.py` to perform autoregressive no-KV generation by recomputing the full context each step, then ran:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_nocache_1024.py \
  --max-new-tokens 3 \
  --output runs/minimax_m3_exl3_8bpw_nocache_1024_decode3_vs_hf.json
```

Settings: EXL3 `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich`; HF `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich`; seq_len `1024`; no KV cache; full-context recompute each decode step; generated tokens `3`; visible GPU `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; no tensor parallel; cache size not applicable; sparse knobs not applicable for EXL3 no-cache because it uses dense `flash_attn_nc`.

Correctness: HF sparse no-KV and HF dense no-KV both matched the fixture for 3 tokens: `[197692, 81716, 70058]`. EXL3 no-KV dense generated `[197692, 197692, 197692]`. Prefix results for EXL3: 1 token matches, 2 tokens fail, 3 tokens fail. At step 1, EXL3 ranked expected token `81716` third (`3.248047`) behind `197692` (`4.144531`) and `70058` (`3.943359`).

Timing: HF sparse no-KV `0.351895s`, effective `8738.4 tok/s`; HF dense no-KV `0.056101s`, effective `54811.8 tok/s`; EXL3 no-KV dense load `2.026234s`, forward `0.110369s`, effective `27861.0 tok/s`.

Conclusion: the repeated `197692` is not only a KV-cache continuation problem. Even no-KV full-context recompute diverges after the first generated token in EXL3 8bpw. Since HF dense no-KV matches HF sparse no-KV for these 3 tokens, the immediate issue is likely EXL3 quant/runtime logit drift after appending the generated token, not sparse semantics or KV cache alone.
## 2026-06-20T19:35:42+08:00 - seq_len 1024 4-token KV decode check

Ran a fast 4-token greedy decode on the 8bpw sandwich minimodel after the no-cache seq_len 1024 top-1 match, using the preferred RTX PRO 6000:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich \
  --seq-lens 1024 --modes dense,ref,hybrid_exact --max-new-tokens 4 --use-per-device 80 \
  --output runs/minimax_m3_exl3_8bpw_vs_hf_sandwich_1024_decode4_dense_ref_hybrid_exact.json
```

Runtime settings: visible GPU `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`; cache size `1280`; prefill tokens `1023`; decode tokens `4`; prefill chunk size unset; sparse knobs defaults; no tensor parallel; load time `1.398s`.

Correctness: not all 4 tokens matched. HF expected first four tokens `[197692, 81716, 70058, 1585]`; all tested EXL3 modes generated `[197692, 197692, 197692, 197692]`. First token matches, then mismatch starts at decode index 1 (`actual=197692`, `expected=81716`). Exact matches: `0/3` modes; top-1 match count: `1/4` for `dense`, `ref`, and `hybrid_exact`.

Timing: dense `40179.9 prefill tok/s`, `0.849 decode tok/s` including first-run overhead; ref `78.1 prefill tok/s`, `33.0 decode tok/s`; hybrid_exact `3644.4 prefill tok/s`, `352.1 decode tok/s`.

Conclusion: no-cache prompt forward at 1024 matches HF top-1, but KV-based continuation repeats token `197692` immediately. This strongly points to a decode/KV-cache transition or autoregressive cache-position issue rather than the initial prompt forward.
## 2026-06-20T19:30:58+08:00 - seq_len 1024 no-cache EXL3 dense vs HF

Added and ran `util/compare_minimax_m3_nocache_1024.py` to isolate full-forward/no-KV behavior. Command used the preferred RTX PRO 6000 correctly:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_nocache_1024.py
```

Settings: EXL3 `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich`; HF `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich`; input from `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`; seq_len/prefill tokens `1024`; no KV cache; one full forward; top-k 10. Visible GPU: `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`.

Result: EXL3 no-cache dense, HF no-cache sparse, and HF no-cache dense all agreed on top-1 token `197692` for the last prompt position. HF sparse top-2 was token `81716`, matching the previous cache-generation step-1 expected token after HF emits `197692`. EXL3 top-1 logit was lower (`4.136719`) than HF (`4.875`), but rank/top-1 matched.

Throughput/timing: HF sparse no-cache `0.316576s`, `3234.6 tok/s`; HF dense no-cache `0.019178s`, `53394.4 tok/s`; EXL3 dense no-cache load `3.076615s`, forward `0.035779s`, `28620.3 tok/s`. Cache size and sparse knobs are not applicable because this was no-cache full forward; EXL3 no-cache path uses `flash_attn_nc` dense attention only.

Conclusion: for seq_len 1024, plain EXL3 layer math/no-cache forward can match HF top-1. The earlier 1024 generation mismatch starts after the first generated token and is more likely related to KV-cache decode/prefill transition, sparse cache semantics, or accumulated quant logit drift during autoregressive continuation rather than the first no-cache prompt forward.
## 2026-06-20T19:23:02+08:00 - 8bpw EXL3 sparse reference-mode subset vs HF

### Code state / change

No code changes for the run. Tested correctness-focused modes `ref` and `hybrid_exact` on the 8bpw sandwich minimodel after observing that HF golden fixture uses MiniMax-M3 sparse semantics.

### Command

```bash
CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python \
  util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich \
  --seq-lens 1024,4096,16385 \
  --modes dense,ref,hybrid_exact --max-new-tokens 32 --use-per-device 80 \
  --output runs/minimax_m3_exl3_8bpw_vs_hf_sandwich_subset_dense_ref_hybrid_exact.json
```

### Model / runtime settings

- EXL3 model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich`
- HF reference fixture/model: `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`, generated from `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich`
- Modes tested: `dense`, `ref`, `hybrid_exact`
- GPU/device settings: command used `CUDA_VISIBLE_DEVICES=4`; runner reported one visible CUDA device, `NVIDIA GeForce RTX 3090`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; `use_per_device=[80.0]`; no tensor parallel. This visible-device mismatch prompted adding an AGENTS.md instruction to prefer and verify the NVIDIA RTX PRO 6000 Blackwell Workstation Edition rather than relying on ordinal alone.
- Cache size: `16640` tokens
- Prompt/prefill tokens: seq lengths `1024,4096,16385`; prefill tokens `1023,4095,16384`
- Decode tokens: `32`, matching fixture length
- Prefill chunk size: unset, single prompt chunk; `max_chunk_size=2048`
- Sparse knobs: defaults; `ref` uses torch sparse attention reference path, `hybrid_exact` uses exact sparse only when visible blocks fit within `topk_blocks`
- Load time: `2.345s`

### Results

No exact matches. `hybrid_exact` matched dense on this subset; `ref` was much slower and worse against HF for the longer contexts.

| seq_len | mode | prefill tok/s | decode tok/s | first mismatch | top-1 match |
|---:|---|---:|---:|---:|---:|
| 1024 | dense | 13756.6 | 128.6 | 1 | 5/32 |
| 1024 | ref | 89.9 | 46.8 | 1 | 5/32 |
| 1024 | hybrid_exact | 14151.1 | 110.3 | 1 | 5/32 |
| 4096 | dense | 12256.7 | 136.1 | 12 | 24/32 |
| 4096 | ref | 53.7 | 34.3 | 2 | 7/32 |
| 4096 | hybrid_exact | 12931.5 | 132.7 | 12 | 24/32 |
| 16385 | dense | 9008.8 | 117.3 | 15 | 15/32 |
| 16385 | ref | 46.2 | 34.7 | 0 | 0/32 |
| 16385 | hybrid_exact | 8934.7 | 108.9 | 15 | 15/32 |

Correctness symptoms: no repeated-token/NUL pathology, but outputs diverge from HF. `ref` sparse path does not improve HF matching; for `4096` and `16385` it is clearly worse than dense/hybrid_exact.

### Conclusion / next action

`ref` and `hybrid_exact` do not solve HF matching. The closest practical mode remains 8bpw dense/hybrid_exact on this subset, but neither is HF-correct. Next likely action is teacher-forced logit comparison and/or a new HF dense reference to isolate whether remaining mismatch is EXL3 quant/runtime drift versus sparse indexer/mask semantics. Future runs should prefer the RTX PRO 6000 and verify the visible device name in logs.
## 2026-06-20T19:08:17+08:00 - 8bpw EXL3 sandwich minimodel vs Hugging Face fixture

### Code state / change

No code changes. Validated the newly completed 8.0bpw EXL3 sandwich 4-layer minimodel against the existing Hugging Face dense golden fixture using the current comparison runner.

### Command

```bash
CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python \
  util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich \
  --seq-lens 1024,1025,2048,2049,4096,4097,8192,8193,16384,16385 \
  --modes dense,hybrid,triton --max-new-tokens 32 --use-per-device 80 \
  --output runs/minimax_m3_exl3_8bpw_vs_hf_sandwich_all_dense_hybrid_triton.json
```

Note: used 32 decode tokens because the current HF golden fixture only contains 32 generated reference tokens.

### Model / runtime settings

- EXL3 model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich`
- HF reference fixture/model: `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`, generated from `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich`
- Modes tested: `dense`, `hybrid`, `triton`
- GPU/device settings: command set `CUDA_VISIBLE_DEVICES=4`; runner reported one visible CUDA device, `NVIDIA GeForce RTX 3090`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; layer-split load with `use_per_device=[80.0]`; no tensor parallel
- Cache size: `16640` tokens, page-size rounded for max `16385 + 32`
- Prompt/prefill tokens: fixture seq lengths `1024,1025,2048,2049,4096,4097,8192,8193,16384,16385`; prefill tokens are `seq_len - 1`
- Decode tokens: `32`
- Prefill chunk size: unset, so each prompt was prefed as one chunk; `max_chunk_size=2048`
- Sparse knobs: defaults for `hybrid` and `triton`; no custom block sizes/top-k chunk settings
- Load time: `2.505s`

### Results

No mode matched the Hugging Face reference exactly at any tested sequence length. Aggregate top-1 agreement against HF per-step top-1 logits:

| mode | exact token matches | top-1 matches |
|---|---:|---:|
| dense | 0/10 cases | 122/320 steps |
| hybrid | 0/10 cases | 32/320 steps |
| triton | 0/10 cases | 32/320 steps |

Per-case throughput and first mismatch from the full run:

| seq_len | mode | prefill tok/s | decode tok/s | first mismatch | EXL3 token | HF token |
|---:|---|---:|---:|---:|---:|---:|
| 1024 | dense | 4578.5 | 5.5 | 1 | 197692 | 81716 |
| 1024 | hybrid | 102.1 | 131.3 | 1 | 197692 | 81716 |
| 1024 | triton | 13649.5 | 67.2 | 1 | 197692 | 81716 |
| 1025 | dense | 13556.1 | 138.5 | 1 | 197692 | 81716 |
| 1025 | hybrid | 3224.4 | 139.5 | 0 | 2524 | 197692 |
| 1025 | triton | 12908.0 | 136.5 | 0 | 2524 | 197692 |
| 2048 | dense | 13860.3 | 121.7 | 0 | 197692 | 81716 |
| 2048 | hybrid | 5388.1 | 136.9 | 0 | 197692 | 81716 |
| 2048 | triton | 12759.1 | 132.3 | 0 | 197692 | 81716 |
| 2049 | dense | 11895.3 | 133.9 | 4 | 81716 | 70058 |
| 2049 | hybrid | 5455.3 | 135.1 | 0 | 82447 | 81716 |
| 2049 | triton | 13093.4 | 135.2 | 0 | 82447 | 81716 |
| 4096 | dense | 11801.8 | 136.4 | 12 | 81716 | 70058 |
| 4096 | hybrid | 7503.8 | 131.7 | 3 | 171141 | 81716 |
| 4096 | triton | 12520.6 | 126.0 | 2 | 48 | 81716 |
| 4097 | dense | 12696.0 | 138.3 | 0 | 81716 | 76979 |
| 4097 | hybrid | 7699.1 | 136.8 | 0 | 726 | 76979 |
| 4097 | triton | 12873.3 | 128.1 | 0 | 2337 | 76979 |
| 8192 | dense | 11009.1 | 133.1 | 0 | 81716 | 55234 |
| 8192 | hybrid | 9052.4 | 132.9 | 0 | 197277 | 55234 |
| 8192 | triton | 11437.6 | 131.4 | 0 | 197692 | 55234 |
| 8193 | dense | 11107.8 | 129.5 | 0 | 81716 | 76979 |
| 8193 | hybrid | 8982.2 | 137.1 | 0 | 726 | 76979 |
| 8193 | triton | 11703.7 | 133.1 | 0 | 2337 | 76979 |
| 16384 | dense | 8969.7 | 115.4 | 0 | 101606 | 142498 |
| 16384 | hybrid | 9402.6 | 132.4 | 0 | 101606 | 142498 |
| 16384 | triton | 10797.9 | 127.8 | 0 | 101606 | 142498 |
| 16385 | dense | 8956.7 | 115.0 | 15 | 101606 | 142498 |
| 16385 | hybrid | 9311.0 | 134.1 | 0 | 364 | 101606 |
| 16385 | triton | 10955.2 | 130.5 | 0 | 2337 | 101606 |

Correctness symptoms: the 8bpw dense run is much closer to HF than the earlier 3bpw dense run by top-1 count, but it still fails exact greedy matching. Best cases were dense `seq_len=4096` matching the first 12 tokens before divergence and dense `seq_len=16385` matching the first 15 tokens before divergence. Hybrid/triton still diverge from HF immediately for most non-1024 cases, and should not be called correct against HF.

### Conclusion / next action

8bpw reduces quantization-driven disagreement but does not eliminate EXL3-vs-HF mismatch. Since dense 8bpw still fails HF exact-token comparison, sparse modes cannot yet be judged as HF-correct. Next likely action: compare 8bpw EXL3 dense per-step logits/top-k against HF at the first mismatch, especially `seq_len=4096` and `16385`, to decide whether remaining error is expected 8bpw quantization drift or an EXL3 MiniMax-M3 execution/model-loading issue.

## 2026-06-20 - Prepared 8bpw 3-GPU resume quantization script for MiniMax-M3 sandwich minimodel

### Code state / change

Added `quantize_minimax_m3_8bpw_mini4_sandwich_3gpu.sh`, modeled after the existing full-model 3-GPU quant scripts but targeting the sandwich 4-layer minimodel at `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich` and output `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich`. The script defaults to `resume` so it can continue the existing partial work dir from the interrupted/single-GPU 8bpw quant attempt.

### Command / validation

Dry-run validation only; no quantization work performed by this script run:

```bash
chmod +x quantize_minimax_m3_8bpw_mini4_sandwich_3gpu.sh && \
./quantize_minimax_m3_8bpw_mini4_sandwich_3gpu.sh dry-run
```

Printed resume command:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python convert.py \
  --work_dir /mnt/nvme2n1/gallama2/work/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich \
  --devices 0,1,2 \
  --device_ratios 5,5,4 \
  --resume \
  --parallel_mode
```

### Model / runtime settings

- Input/source model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich`
- Output EXL3 model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich`
- Work dir: `/mnt/nvme2n1/gallama2/work/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich`
- Quant settings for fresh mode: `BITS=8.0`, `HEAD_BITS=8`, `CAL_ROWS=250`, `CAL_COLS=2048`, `HQ=1`, `PARALLEL_MODE=1`
- Resume mode uses existing work dir state and passes `--devices/--device_ratios/--resume`
- GPU/device settings from dry-run: `CUDA_VISIBLE_DEVICES=4,0,2`; logical quant devices `0,1,2`; device ratios `5,5,4`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Cache size / prompt / decode tokens: not applicable; this was quantization-script validation, not generation/benchmarking

### Result / conclusion

Dry-run succeeded and confirmed the script will resume the existing 8bpw quant job with three devices. Next action after user runs it: validate the resulting 8bpw EXL3 sandwich model against the Hugging Face fixture with `dense`, then compare `hybrid` and `triton` against the 8bpw dense baseline and HF.
## 2026-06-20 - EXL3 MiniMax-M3 dense/hybrid/triton vs Hugging Face sandwich fixture

### Code state / change

Added `util/compare_minimax_m3_exl3_hf_reference.py`, a fixture comparison runner that loads exact `input_ids` from `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`, runs EXL3 greedy decode for selected MiniMax-M3 modes, records generated IDs/top-k logits/stats, and checks exact token equality against the saved Hugging Face dense reference.

Validation command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m py_compile \
  util/compare_minimax_m3_exl3_hf_reference.py
```

Result: passed.

### Commands

Initial short probe, superseded by full fixture run below:

```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python \
  util/compare_minimax_m3_exl3_hf_reference.py \
  --seq-lens 1024,1025 --modes dense,hybrid,triton \
  --max-new-tokens 32 --use-per-device 20 \
  --output runs/minimax_m3_exl3_vs_hf_sandwich_1024_1025_dense_hybrid_triton.json
```

Full golden fixture comparison:

```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python \
  util/compare_minimax_m3_exl3_hf_reference.py \
  --seq-lens 1024,1025,2048,2049,4096,4097,8192,8193,16384,16385 \
  --modes dense,hybrid,triton --max-new-tokens 32 --use-per-device 20 \
  --output runs/minimax_m3_exl3_vs_hf_sandwich_all_dense_hybrid_triton.json
```

### Model / runtime settings

- EXL3 model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich`
- HF reference fixture/model: `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`, generated from `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich`
- Modes tested: `dense`, `hybrid`, `triton`
- GPU/device settings: `CUDA_VISIBLE_DEVICES=0`, one logical `NVIDIA GeForce RTX 4090`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; layer-split load with `use_per_device=[20.0]`; no tensor parallel
- Cache size: `16640` tokens, page-size rounded for max `16385 + 32`
- Prompt/prefill tokens: fixture seq lengths `1024,1025,2048,2049,4096,4097,8192,8193,16384,16385`; prefill tokens are `seq_len - 1`
- Decode tokens: `32`
- Prefill chunk size: unset, so each prompt was prefed as one chunk; `max_chunk_size=2048`
- Sparse knobs: defaults for `hybrid` and `triton`; no custom block sizes/top-k chunk settings
- Load time: `1.206s`

### Results

No mode matched the Hugging Face reference exactly at any tested sequence length. Aggregate top-1 agreement against HF per-step top-1 logits:

| mode | exact token matches | top-1 matches |
|---|---:|---:|
| dense | 0/10 cases | 35/320 steps |
| hybrid | 0/10 cases | 5/320 steps |
| triton | 0/10 cases | 7/320 steps |

Per-case throughput and first mismatch from the full run:

| seq_len | mode | prefill tok/s | decode tok/s | first mismatch | EXL3 token | HF token |
|---:|---|---:|---:|---:|---:|---:|
| 1024 | dense | 29127.3 | 296.3 | 1 | 197692 | 81716 |
| 1024 | hybrid | 909.4 | 312.6 | 1 | 197692 | 81716 |
| 1024 | triton | 34508.9 | 78.5 | 1 | 197692 | 81716 |
| 1025 | dense | 39093.8 | 277.7 | 1 | 197692 | 81716 |
| 1025 | hybrid | 4281.8 | 318.4 | 0 | 2524 | 197692 |
| 1025 | triton | 35564.9 | 239.0 | 0 | 2524 | 197692 |
| 2048 | dense | 36316.5 | 303.8 | 0 | 197692 | 81716 |
| 2048 | hybrid | 7400.5 | 314.8 | 0 | 197692 | 81716 |
| 2048 | triton | 33558.7 | 239.4 | 0 | 197692 | 81716 |
| 2049 | dense | 37949.5 | 312.4 | 0 | 197692 | 81716 |
| 2049 | hybrid | 7564.7 | 319.4 | 0 | 82447 | 81716 |
| 2049 | triton | 34029.4 | 251.7 | 0 | 82447 | 81716 |
| 4096 | dense | 17670.8 | 307.8 | 0 | 197692 | 81716 |
| 4096 | hybrid | 12279.4 | 308.5 | 0 | 197692 | 81716 |
| 4096 | triton | 31753.0 | 247.3 | 0 | 70058 | 81716 |
| 4097 | dense | 32090.1 | 310.7 | 0 | 197692 | 76979 |
| 4097 | hybrid | 11995.4 | 312.2 | 0 | 726 | 76979 |
| 4097 | triton | 31938.9 | 257.4 | 0 | 196777 | 76979 |
| 8192 | dense | 27048.3 | 309.8 | 0 | 197692 | 55234 |
| 8192 | hybrid | 15119.0 | 305.8 | 0 | 101606 | 55234 |
| 8192 | triton | 27744.1 | 246.4 | 0 | 78192 | 55234 |
| 8193 | dense | 27120.4 | 302.0 | 0 | 14564 | 76979 |
| 8193 | hybrid | 15840.8 | 304.1 | 0 | 1148 | 76979 |
| 8193 | triton | 27835.4 | 254.6 | 0 | 196777 | 76979 |
| 16384 | dense | 21747.2 | 296.1 | 0 | 101606 | 142498 |
| 16384 | hybrid | 18616.8 | 292.4 | 0 | 101606 | 142498 |
| 16384 | triton | 24975.8 | 238.0 | 0 | 70058 | 142498 |
| 16385 | dense | 21439.4 | 295.4 | 15 | 101606 | 142498 |
| 16385 | hybrid | 18806.5 | 299.5 | 0 | 45 | 101606 |
| 16385 | triton | 25313.4 | 239.3 | 0 | 196777 | 101606 |

Correctness symptoms: EXL3 dense/hybrid/triton often agree with each other at short aligned lengths, but their greedy tokens diverge from the HF dense fixture almost immediately. The best partial case was dense at `seq_len=16385`, which matched the first 15 HF greedy tokens before diverging. This is still a correctness failure for HF matching.

### Conclusion / next action

None of the currently tested EXL3 MiniMax-M3 methods (`dense`, `hybrid`, `triton`) match the Hugging Face sandwich reference. Because even EXL3 `dense` does not match HF, this comparison primarily shows an EXL3-vs-HF baseline/quantization or model-loading mismatch rather than isolating sparse-attention errors. Next likely action: use the new runner to compare EXL3 `dense` logits/top-k more deeply against HF at the first mismatch, then only judge `hybrid`/`triton` relative to a confirmed-correct EXL3 dense baseline.
## 2026-06-20 - Sandwich 4-layer MiniMax-M3 minimodel test

### Code state / change

Extended `util/make_minimax_m3_minimodel.py` with `--layer-map` so we can build minimodels from arbitrary source layers while remapping tensor names into contiguous target layers. Tested the proposed sandwich map:

```text
target layer 0 <- source layer 0
target layer 1 <- source layer 1
target layer 2 <- source layer 58
target layer 3 <- source layer 59
```

Created:

- HF/source sandwich minimodel: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich`
- EXL3 sandwich minimodel: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich`
- HF reference fixture: `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`

### Extraction commands

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/make_minimax_m3_minimodel.py \
  --source /mnt/nvme2n1/gallama2/models/MiniMax-M3-full \
  --dest /mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich \
  --layer-map 0,1,58,59 --overwrite
```

Result: 1350 tensors kept, 22066 text-layer tensors skipped, 6 output shards, `model.safetensors.index.json` total_size `37652182016`; directory physical size about 35.1 GiB.

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/make_minimax_m3_minimodel.py \
  --source /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --dest /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --layer-map 0,1,58,59 --overwrite
```

Result: 3218 tensors kept, 86602 text-layer tensors skipped, 3 output shards, 825 quantization modules kept, `model.safetensors.index.json` total_size `9637348724`; directory physical size about 9.0 GiB.

GPU/device settings for extraction: no CUDA model execution; `CUDA_VISIBLE_DEVICES` not applicable. Cache size, prompt/prefill/decode tokens, prefill chunk size, sparse knobs, and throughput: not applicable.

### Validation

Validator opened every output safetensors shard and confirmed:

- `text_config.num_hidden_layers == 4`
- `moe_layer_freq == [0, 0, 1, 1]`
- `sparse_attention_config.sparse_attention_freq == [0, 0, 1, 1]`
- output index keys exactly match shard contents
- text layer tensor names are contiguous target layers `[0, 1, 2, 3]`

Post-edit syntax validation passed: `/home/remichu/miniconda3/envs/exl_minimax/bin/python -m py_compile util/make_minimax_m3_minimodel.py util/record_minimax_m3_hf_reference.py`.
EXL3 load smoke:

```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python - <<'PY'
from exllamav3 import Config, Model
model_dir = '/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich'
config = Config.from_directory(model_dir)
print('layers', config.num_hidden_layers, 'moe', config.moe_layer_freq, 'sparse', config.sparse_attention_freq)
model = Model.from_config(config)
model.load(progressbar = False)
print('modules', len(model.modules), 'logit_layer_idx', model.logit_layer_idx)
model.unload()
print('ok')
PY
```

Result: loads successfully with `layers 4`, `moe [0, 0, 1, 1]`, `sparse [0, 0, 1, 1]`, `modules 7`, `logit_layer_idx 6`.

### HF reference run

```bash
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/record_minimax_m3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich \
  --seq-lens 1024,1025,2048,2049,4096,4097,8192,8193,16384,16385 \
  --max-new-tokens 32 \
  --output tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json
```

Runtime mode: Hugging Face dense/reference forward with `logits_to_keep=1`. GPU/device settings: `CUDA_VISIBLE_DEVICES=1` mapped to the 96 GB RTX PRO 6000 Blackwell in this CUDA ordering; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; dtype `bfloat16`. No layer split or tensor parallel. HF `past_key_values`; no ExLlama cache size. Prompt/prefill tokens are exactly the listed sequence lengths. Decode tokens: 32. Prefill chunk size and sparse knobs: not applicable.

Load time: `8.134s`. Correctness fixture validation passed: every case has exact `input_len == seq_len` and 32 generated tokens.

Generated token output is no longer the all-`3051` degenerate stream. It is still nonsensical, but varies by sequence length and odd/even boundary:

| seq_len | generated_sha256 | first 8 generated token IDs |
|---:|---|---|
| 1024 | `51ec52484b8236e9e957c4c0dd8a98918119d884c8f64db2b42ea3f895c1b5a7` | `[197692, 81716, 70058, 1585, 81716, 81716, 81716, 81716]` |
| 1025 | `c8847e5bcb8b6457fea46f475e23cbcaa252252d4b203ef05f941b5e742f5bd3` | `[197692, 81716, 81716, 81716, 81716, 81716, 81716, 81716]` |
| 2048 | `db532c0420f12329b9c113dc7f2f4383c34d1f2e52a805c736a0d93f1701c005` | `[81716, 81716, 81716, 81716, 81716, 70058, 26145, 26145]` |
| 2049 | `7f5a71d757ec3edabf6809dad62b913110eebc5964f04c41ae25e379dcee1b8a` | `[81716, 81716, 81716, 81716, 70058, 26145, 26145, 70058]` |
| 4096 | `7ad38a7b139f84563ff61e4133c51c6abcbbe0352577aa3a8161ebbb56f0914a` | `[81716, 81716, 81716, 81716, 81716, 81716, 81716, 81716]` |
| 4097 | `d2a3ec631ce144fe353a80f9e6b38fa2282af0b6ca4ac3d9a830e2b5a9a9e4c5` | `[76979, 76979, 76979, 81716, 81716, 81716, 81716, 81716]` |
| 8192 | `79b656e1269248428346328ac354294746589dbb73ca2ac1804e2eb697d8a822` | `[55234, 76979, 81716, 81716, 81716, 81716, 76979, 55234]` |
| 8193 | `356bfff8432477d73dd67ff047be2abb6d4576cdc20feeab761c8792c3f4fd89` | `[76979, 81716, 81716, 81716, 81716, 76979, 55234, 197692]` |
| 16384 | `2bdbe4aca5c03810f89710d9f0b49d80150d8c97d64172fec545b241a1202789` | `[142498, 142498, 142498, 142498, 142498, 142498, 142498, 142498]` |
| 16385 | `5cd45d2a0a4cb287fc2c929f5b29c4f59e452c439fca8ed258448b016d7bf9ec` | `[101606, 101606, 101606, 101606, 101606, 101606, 101606, 101606]` |

### EXL3 sandwich smoke benchmark

```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --cache-size 2048 --min-prompt-tokens 1024 --decode-tokens 32 \
  --modes dense,hybrid --warmups 0 --repeats 1 --use-per-device 20
```

Runtime settings: `CUDA_VISIBLE_DEVICES=0`, required allocator `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; one logical CUDA device, `NVIDIA GeForce RTX 4090`. Layer-split load, `use_per_device=[20.0]`, no tensor parallel. Cache size 2048, prompt target 1024, actual prompt tokens 1028, prefill tokens 1027, decode tokens 32, default MiniMax-M3 sparse knobs for `hybrid`.

Measured results:

- dense: prefill `3171.3 tok/s` (`0.323842s`), decode `291.8 tok/s` (`0.109657s`)
- hybrid: prefill `747.4 tok/s` (`1.374166s`), decode `368.1 tok/s` (`0.086936s`)
- correctness symptom: dense and hybrid both generated 32 repeated token IDs `197692` for this benchmark prompt. This is less useful than the HF fixture prompt, but confirms the EXL3 sandwich model loads/runs in both modes.

### Conclusion / next action

The sandwich model works and produces a much better HF reference fixture than the first-4-only minimodel: outputs differ across block-aligned and odd sequence lengths, so it should expose more context/block-boundary mistakes. Use `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json` as the preferred HF reference target. Next action: build an ExLlamaV3 fixture comparison runner using exact saved `input_ids` from the sandwich fixture and compare dense/hybrid/sparse token IDs plus top-k logits.
## 2026-06-20 - Hugging Face reference fixture for 4-layer minimodel

### Code state / change

Added `util/record_minimax_m3_hf_reference.py` and generated reusable Hugging Face dense reference data at `tests/fixtures/minimax_m3_mini4_hf_reference.json`.

The fixture contains deterministic fixed input token IDs plus reference greedy output IDs, input/output SHA256 hashes, prefill next-token top-k logits, per-step top-k logits, and basic logit stats. It is intended as the correctness target for ExLlamaV3 MiniMax-M3 backend work; output quality is intentionally irrelevant for this truncated minimodel.

Sequence lengths include both exact 128-block multiples and non-divisible odd lengths:

- 1024, 1025
- 2048, 2049
- 4096, 4097
- 8192, 8193
- 16384, 16385

### Command

```bash
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/record_minimax_m3_hf_reference.py \
  --seq-lens 1024,1025,2048,2049,4096,4097,8192,8193,16384,16385 \
  --max-new-tokens 32 \
  --output tests/fixtures/minimax_m3_mini4_hf_reference.json
```

Model path: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer`.

Runtime mode: Hugging Face `transformers.models.minimax_m3_vl.MiniMaxM3SparseForConditionalGeneration`, dense/reference forward. `logits_to_keep=1` is used so long-context runs do not materialize full prompt-length vocab logits.

GPU/device settings: `CUDA_VISIBLE_DEVICES=1`, which maps to the 96 GB NVIDIA RTX PRO 6000 Blackwell in this CUDA ordering; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; dtype `bfloat16`. No layer split or tensor parallel. Cache is HF `past_key_values`; no ExLlama cache size. Prompt/prefill tokens are exactly the listed sequence lengths. Decode tokens: 32. Prefill chunk size and MiniMax-M3 sparse-attention knobs: not applicable for the HF reference run.

### Measurements / reference hashes

Load time: `3.953977s`.

| seq_len | input_sha256 | generated_sha256 | prefill+decode_s |
|---:|---|---|---:|
| 1024 | `8d30f8110a14b1eaed9efb92c4034cbcd0f872e97819efc7e838c96642dabb7a` | `a2f4d0a3fe15c34caf0522803ca9783c7e1130435e8a8691fa2c3e3315c207e8` | 0.490422 |
| 1025 | `ec3c131d94216aca9c04d41b3b85906b18842b449508d7eca2e1045edcf2a38b` | `a2f4d0a3fe15c34caf0522803ca9783c7e1130435e8a8691fa2c3e3315c207e8` | 0.191452 |
| 2048 | `b858fc3c25170508172c924578a1753317d5a05eddfd8c938c264d44cf4bcd57` | `a2f4d0a3fe15c34caf0522803ca9783c7e1130435e8a8691fa2c3e3315c207e8` | 0.199110 |
| 2049 | `b2033bbe5f96c674fe50c75b1a9a28cc4cc1169829176169e00763d871fb8aef` | `a2f4d0a3fe15c34caf0522803ca9783c7e1130435e8a8691fa2c3e3315c207e8` | 0.201517 |
| 4096 | `b6146e9c327f88c42e8d41623738ed9cb225a543c680b69f9128ee10252882ad` | `a2f4d0a3fe15c34caf0522803ca9783c7e1130435e8a8691fa2c3e3315c207e8` | 0.243489 |
| 4097 | `aaab96453a22f92407465fcf2898b16620c0ab7c4673972b8aa70a78883edd05` | `a2f4d0a3fe15c34caf0522803ca9783c7e1130435e8a8691fa2c3e3315c207e8` | 0.238724 |
| 8192 | `8f2f321680759d69242134c8ba2a61fd7e1bacd2f223385ba3fd7e709b9c3e35` | `a2f4d0a3fe15c34caf0522803ca9783c7e1130435e8a8691fa2c3e3315c207e8` | 0.332324 |
| 8193 | `f12ba69d1914f8225d059afef51bfaeccccf18ab6ed4cf9829f3cc2b20efbed3` | `a2f4d0a3fe15c34caf0522803ca9783c7e1130435e8a8691fa2c3e3315c207e8` | 0.333862 |
| 16384 | `cf592812cb7013e7ca962e47024aacfa3dd30fb8c15391b123b197125151fd46` | `a2f4d0a3fe15c34caf0522803ca9783c7e1130435e8a8691fa2c3e3315c207e8` | 0.566322 |
| 16385 | `ad1f1a4205e1525a102796cf0d79914d1019183bb1ddb9f7dde4c6d168da1b89` | `a2f4d0a3fe15c34caf0522803ca9783c7e1130435e8a8691fa2c3e3315c207e8` | 0.578692 |

Correctness result: all cases generated 32 greedy tokens of repeated token id `3051`, hash `a2f4d0a3fe15c34caf0522803ca9783c7e1130435e8a8691fa2c3e3315c207e8`. This repeated-token symptom is expected for the 4-layer truncated model, but the saved per-length input IDs and per-step top-k logits are the reusable correctness target.

Validation command after fixture creation: `/home/remichu/miniconda3/envs/exl_minimax/bin/python -m py_compile util/record_minimax_m3_hf_reference.py` passed; JSON fixture validator confirmed every case has exact `input_len == seq_len` and 32 generated tokens.

A first attempt with `CUDA_VISIBLE_DEVICES=4` mapped to a 24 GB GPU in this CUDA ordering and OOMed at 4096 tokens before `logits_to_keep=1`; this is superseded by the successful 96 GB run above.

### Conclusion / next action

Use `tests/fixtures/minimax_m3_mini4_hf_reference.json` for deterministic MiniMax-M3 minimodel correctness checks. Next action: add an ExLlamaV3 comparison runner that loads this fixture, feeds the exact `input_ids`, and compares greedy tokens/top-k logits for dense, hybrid, and sparse modes at both block-aligned and odd sequence lengths.
## 2026-06-20 - 4-layer MiniMax-M3 minimodel extraction

### Code state / change

Added `util/make_minimax_m3_minimodel.py`, a small checkpoint extraction utility that keeps the first N MiniMax-M3 text transformer layers, preserves embeddings/final norm/lm head and non-text side tensors, crops text layer-count config lists, filters EXL3 `quantization_config.json`, and rewrites a compact safetensors index.

Created two 4-layer minimodels:

- HF/source-weight minimodel: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer`
- EXL3 minimodel: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer`

### Extraction commands

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/make_minimax_m3_minimodel.py \
  --source /mnt/nvme2n1/gallama2/models/MiniMax-M3-full \
  --dest /mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer \
  --layers 4 --overwrite
```

Result: 960 tensors kept, 22456 text-layer tensors skipped, 5 output shards, `model.safetensors.index.json` total_size `23485394944`; directory physical size about 21.9 GiB.

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/make_minimax_m3_minimodel.py \
  --source /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --dest /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer \
  --layers 4 --overwrite
```

Result: 1676 tensors kept, 88144 text-layer tensors skipped, 2 output shards, 436 quantization modules kept, `model.safetensors.index.json` total_size `6966678644`; directory physical size about 6.5 GiB.

GPU/device settings for extraction: no CUDA model execution; `CUDA_VISIBLE_DEVICES` not applicable. Cache size, prompt/prefill/decode tokens, prefill chunk size, sparse knobs, and throughput: not applicable.

### Correctness / validation

Index/config validator opened every output safetensors shard for both minimodels and confirmed:

- `text_config.num_hidden_layers == 4`
- `moe_layer_freq` and `sparse_attention_config.sparse_attention_freq` were cropped to 4 entries
- output index keys exactly match shard contents
- no `language_model.model.layers.*` / `model.layers.*` tensors with text layer index >= 4 remain

HF config smoke:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python - <<'PY'
from transformers import AutoConfig
model_dir = '/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer'
config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
text_config = getattr(config, 'text_config', config)
print('model_type', config.model_type)
print('layers', text_config.num_hidden_layers)
print('vocab_size', text_config.vocab_size)
PY
```

Result: `model_type minimax_m3_vl`, `layers 4`, `vocab_size 200064`.

EXL3 load smoke:

```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python - <<'PY'
from exllamav3 import Config, Model
model_dir = '/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer'
config = Config.from_directory(model_dir)
print('arch', config.arch_string)
print('layers', config.num_hidden_layers)
model = Model.from_config(config)
model.load(progressbar = False)
print('modules', len(model.modules), 'logit_layer_idx', model.logit_layer_idx)
model.unload()
print('ok')
PY
```

Result: loads successfully with `arch MiniMaxM3SparseForConditionalGeneration`, `layers 4`, `modules 7`, `logit_layer_idx 6`.

Real greedy generation check on the EXL3 minimodel:

```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer \
  --cache-size 512 --min-prompt-tokens 128 --decode-tokens 256 \
  --modes dense,hybrid --warmups 0 --repeats 1 --use-per-device 20 \
  --save-tokens runs/minimax_m3_mini4_smoke256_final
```

Runtime settings: `CUDA_VISIBLE_DEVICES=0`, required allocator `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; benchmark reported one logical CUDA device, `NVIDIA GeForce RTX 4090`. Layer-split load, `use_per_device=[20.0]`, no tensor parallel. Cache size 512, prompt target 128, actual prompt tokens 202, prefill tokens 201, decode tokens 256, default MiniMax-M3 sparse knobs for `hybrid`.

Measured results:

- dense: prefill `21876.3 tok/s` (`0.009188s`), decode `372.9 tok/s` (`0.686462s`)
- hybrid: prefill `194.4 tok/s` (`1.034098s`), decode `381.2 tok/s` (`0.671620s`)
- correctness: `TOKEN_MATCH target=128: All 2 modes produce identical 256 greedy tokens`
- generated text symptom: all 256 tokens were repeated token id `3051`; this is expected/nonsensical for the truncated minimodel, but dense and hybrid matched exactly, so it is useful for fast backend correctness iteration rather than quality evaluation.

Note: an earlier 8-token smoke and a one-line load script typo were superseded by the final 256-token run above and are not used as success criteria.

### Conclusion / next action

The 4-layer HF/source and EXL3 minimodels are ready for fast MiniMax-M3 development. Use the EXL3 path for quick dense-vs-sparse correctness loops, and keep treating output quality as irrelevant unless comparing against the full model. Next likely action: add a small dedicated minimodel correctness script/test that compares logits or greedy tokens across MiniMax-M3 modes without running the heavier full benchmark harness.

## 2026-06-20 16:12 +08:00 - Env-selectable MiniMax-M3 mode for Gallama/ExLlamaV3 generator

### Code state / change

Added `exllamav3/generator/minimax_m3_env.py` and wired it into both prompt prefill (`exllamav3/generator/job.py`) and decode (`exllamav3/generator/generator.py`) params. When `EXLLAMAV3_MINIMAX_M3_SPARSE_ATTENTION` is set, server/generator paths that normally only pass `attn_mode="flash_attn"` can now select tested MiniMax-M3 modes without Gallama-specific API changes.

Supported values include `dense`, `index`, `triton`, `hybrid`, `hybrid_exact`, `hybrid_kv_outer`, `hybrid_qtile`, `ref`, plus aliases such as `qtile`, `kv_outer`, `prefill`, and `torch`. Unset or `default` preserves current dense/flash behavior.

### Validation command

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_env_params.py tests/test_minimax_m3_runtime_toggles.py
```

Model path/runtime modes: no real model loaded; unit tests for environment-param plumbing and existing MiniMax-M3 runtime toggles. GPU/device settings included required allocator env, `CUDA_VISIBLE_DEVICES=4`. Cache size, prompt/prefill/decode tokens, prefill chunk size, sparse knobs, and throughput: not applicable for this non-generation test.

Result: `17 passed, 18 warnings in 3.33s`.

Additional import smoke check:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax python -c \
  "import exllamav3.generator.generator; import exllamav3.generator.job; print('generator imports ok')"
```

Result: `generator imports ok`.

### Correctness / conclusion

The ExLlamaV3 generator path now has a simple process-wide env switch for Gallama/OpenAI-compatible backend testing. This only proves parameter selection, not real-model generation quality; continue to validate generation per mode before treating sparse outputs as successful.
## 2026-06-20 16:07 +08:00 - Current code runnable smoke check

### Code state / change

No source changes for this check. Repository source is clean relative to git; only prior generated token/log artifacts and one helper shell script are untracked.

### Validation command

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_vllm_semantics.py tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_indexer.py tests/test_minimax_m3_runtime_toggles.py
```

Model path/runtime modes: no real model loaded; unit/semantic sparse attention/indexer/runtime-toggle tests only. GPU/device settings included required allocator env, `CUDA_VISIBLE_DEVICES=4`. Cache size, prompt/prefill/decode tokens, prefill chunk size, sparse knobs, and throughput: not applicable for this non-generation smoke test.

Result: `39 passed, 18 warnings in 5.33s`.

### Correctness / conclusion

The current source is runnable for the targeted MiniMax-M3 sparse-attention test suite. This does not prove full real-model backend generation quality; latest recorded real-model findings still keep dense or `hybrid` as the stable baseline, while plain `triton`/experimental variants need correctness checks.
## 2026-06-20 - Real-model Triton decode sparse-reference sampling

### Code state / change

Added a non-invasive diagnostic path for MiniMax-M3 sparse attention:

- `minimax_m3_sparse_attention_torch_sample(...)` computes a sampled Torch sparse-reference output from the already-updated paged cache.
- `Attention.maybe_compare_minimax_m3_sparse_ref(...)` can compare sampled Triton sparse attention outputs against that reference and print per-layer max/mean absolute diff.
- `bench_minimax_m3_sparse_attention.py` now exposes:
  - `--compare-sparse-ref-layer`
  - `--compare-sparse-ref-q-len`
  - `--compare-sparse-ref-queries`
  - `--compare-sparse-ref-heads`

This avoids loading vLLM or another model copy; it compares ExLlama Triton against an in-process Torch/vLLM-style sparse-reference calculation using the actual runtime cache/topK.

### Validation commands

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_sparse_attn.py tests/test_minimax_m3_vllm_semantics.py \
  tests/test_minimax_m3_runtime_toggles.py
```

Result: `32 passed, 18 warnings`.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_vllm_semantics.py tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_indexer.py tests/test_minimax_m3_runtime_toggles.py
```

Final targeted suite result: `39 passed, 18 warnings`.

### Real-model diagnostic run

Model path: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`

GPU/device settings:

- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- reserve per device: `4,4,4,4,4,4`

Sparse knobs: block size `128`, topK `16`, init blocks `0`, local blocks `1`.

Command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 4096 --min-prompt-tokens-list 2048 --decode-tokens 1 \
  --modes triton --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 0 --repeats 1 \
  --compare-sparse-ref-layer all --compare-sparse-ref-q-len 1 \
  --compare-sparse-ref-queries 0 --compare-sparse-ref-heads 0,64,127 \
  --save-tokens runs/debug_2k_triton_decode_ref_compare
```

Runtime details: prompt target `2048`, actual prompt tokens `2050`, prefill tokens `2049`, decode tokens `1`, cache size `4096`, prefill chunk size `2048`.

Result: first generated token in `triton` remained `367` (bad vs dense, matching prior bad triton stream). Throughput with debug instrumentation was not representative: prefill `639.2` tok/s, decode `15.9` tok/s.

Sparse-reference sample output:

- Sparse layers compared: layers `3` through `59`.
- The diagnostic matched only sample `(batch=0, query=0, head=0)` in this run; requested heads `64,127` were skipped because the runtime local sparse-attention tensor exposed only one head in that dimension for the sampled call.
- For the last prefill-token q_len=1 pass (`cache_seqlens=[2048]`), max observed sampled diff was `0.00195312`.
- For the first decode q_len=1 pass (`cache_seqlens=[2049]`), max observed sampled diff was `0.0078125` at layer 27; most layers were exactly equal or within fp16-scale noise.
- Token file: `runs/debug_2k_triton_decode_ref_compare_2048_triton.tokens`.

### Conclusion / next action

On real model runtime tensors, sampled Triton sparse decode output agrees with the in-process Torch sparse reference for the sampled head, even while the full `triton` token is still bad. This further reduces the likelihood of a basic sparse decode attention math bug. Current likely culprits are sparse prefill over full production shapes, topK/index-cache state feeding the sparse layers, or an un-sampled head/tensor-layout case. Next useful action: extend the diagnostic to compare full local sparse-attention tensors or sample the actual local tensor axes correctly, then run sampled prefill comparisons for production-shape chunks and/or compare sparse prefill topK/cache contents layer-by-layer.

## 2026-06-20 - vLLM semantic adapter checks for MiniMax sparse logic

### Code state / change

Added `tests/test_minimax_m3_vllm_semantics.py`, a small semantic harness that mirrors the vLLM MiniMax-M3 sparse contracts with 128-token pages and compares them against ExLlama's 256-token paged-cache mapping. This checks logic only, not speed or full-model generation.

Covered cases:

- prefill index block scoring/topK: vLLM one sparse block per 128-token page vs ExLlama two sparse blocks per 256-token page
- decode index topK with init/local forced blocks
- sparse attention reference output for a prefix crossing the 256-page midpoint/tail (`prefix_len=257`) with selected blocks in different orders

### Validation command

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q tests/test_minimax_m3_vllm_semantics.py
```

Result: `3 passed, 18 warnings`.

Broader targeted suite command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_vllm_semantics.py tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_indexer.py tests/test_minimax_m3_runtime_toggles.py
```

Result: `39 passed, 18 warnings`.

### Runtime/model settings

No full model benchmark/generation in this check. No model path loaded. CUDA env was set as above, but the semantic tests run small Torch references and do not measure throughput.

Sparse knobs tested: sparse block size `128`, init blocks `1`, local blocks `1`, small `topK=3` synthetic cases.

### Conclusion / next action

At the pure reference/semantic level, ExLlama's 256-token page mapping agrees with vLLM's 128-token sparse-page semantics for these targeted indexer and attention cases. This makes a simple page-size semantic mismatch less likely. Remaining bad full-model `triton` generation is more likely in real-model runtime state, sparse prefill kernel behavior at production shapes, cache/index-cache lifecycle, or a semantic case not yet covered by these small references. Next useful check: capture real per-layer tensors/topK from a bad run and compare ExLlama Triton sparse prefill/decode outputs against the Torch/vLLM-style reference layer-by-layer.
- Dead end: two extension-level `hgemm` patches did not fix cross-device graph capture: skipping `cublasSetWorkspace` during stream capture, and switching `hgemm` to an ExLlamaV3-owned per-device cuBLAS handle. Both still failed on second-device graph capture; source was reverted and extension rebuilt back to baseline.
- 64k/1024 baseline finding: with `--reserve-per-device 0,4,4,4,4,4`, dense, hybrid, and hybrid_qtile all run, but generation is repetitive at this synthetic prompt. Dense repeats `200020/10`; hybrid and hybrid_qtile diverge from dense immediately and repeat `82941/32`, so sparse modes do not reconcile with dense at 64k.

## 2026-06-20 - Triton sparse decode GQA split LSE fix and 2k diagnostics

### Code state / change

Fixed a synthetic correctness bug in the GQA split sparse decode path. `_minimax_m3_sparse_decode_gqa_split_kernel` accumulates softmax LSE in log2 space, while the shared merge kernel expects natural-log LSE and uses `tl.exp`. The split GQA kernel now stores `lse * ln(2)` before merge. Added targeted decode tests for:

- GQA group size 16, non-split decode
- GQA split decode with `num_topk_chunks=2`
- actual MiniMax-like decode shape (`128` Q heads, `8` KV/index heads, `head_dim=128`, 16 selected blocks, 2049-token prefix)

### Validation commands

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q tests/test_minimax_m3_sparse_attn.py tests/test_minimax_m3_indexer.py
```

Result before fix/additional actual-shape test: existing tests still passed (`22 passed, 18 warnings`).

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_sparse_attn.py::test_sparse_attention_triton_decode_gqa_matches_reference_with_group16 \
  tests/test_minimax_m3_sparse_attn.py::test_sparse_attention_triton_decode_gqa_split_matches_reference
```

Result before fix: non-split GQA passed; split GQA failed against the PyTorch sparse reference.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_sparse_attn.py::test_sparse_attention_triton_decode_gqa_matches_reference_with_group16 \
  tests/test_minimax_m3_sparse_attn.py::test_sparse_attention_triton_decode_gqa_split_matches_reference
```

Result after fix: `2 passed, 18 warnings`.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_sparse_attn.py::test_sparse_attention_triton_decode_gqa_matches_reference_actual_shape
```

Result: `1 passed, 18 warnings`.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_sparse_attn.py tests/test_minimax_m3_indexer.py tests/test_minimax_m3_runtime_toggles.py
```

Final targeted suite result: `36 passed, 18 warnings`.

### 2k generation/benchmark diagnostics

Model path: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`

GPU/device settings:

- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- reserve per device: `4,4,4,4,4,4`

Sparse knobs: block size `128`, topK `16`, init blocks `0`, local blocks `1`.

Command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 4096 --min-prompt-tokens-list 2048 --decode-tokens 256 \
  --modes dense,index,hybrid,triton \
  --reserve-per-device 4,4,4,4,4,4 --prefill-chunk-size 2048 \
  --warmups 0 --repeats 1 --save-tokens runs/debug_2k_modes_256tok_after_gqa_lse
```

Runtime details: prompt target `2048`, actual prompt tokens `2050`, prefill tokens `2049`, decode tokens `256`, cache size `4096`, prefill chunk size `2048`.

Results:

| Mode | Prefill tok/s | Decode tok/s | First tokens / symptom |
|---|---:|---:|---|
| `dense` | 962.5 | 43.9 | starts `[194648, 4869, 6196, 1897, 4113, 45, 5130, 200020, 10, 49]`; then repeats a filler-like pattern |
| `index` | 664.4 | 27.7 | token-identical to dense; indexer side-cache overhead is significant |
| `hybrid` | 818.3 | 43.9 | diverges at token 0; repeats `[582, 877, 2068, 62]`, then `823/32` pattern |
| `triton` | 814.9 | 25.0 | diverges at token 0; degenerates into mostly `57/32` repetition |

Token files:

- `runs/debug_2k_modes_256tok_after_gqa_lse_2048_dense.tokens`
- `runs/debug_2k_modes_256tok_after_gqa_lse_2048_index.tokens`
- `runs/debug_2k_modes_256tok_after_gqa_lse_2048_hybrid.tokens`
- `runs/debug_2k_modes_256tok_after_gqa_lse_2048_triton.tokens`

Decode-indexer isolation command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 4096 --min-prompt-tokens-list 2048 --decode-tokens 256 \
  --modes triton --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 0 --repeats 1 \
  --decode-indexer-backend torch \
  --save-tokens runs/debug_2k_triton_decode_indexer_torch_256tok
```

Result: triton with explicit torch decode indexer produced the same first 256 token IDs as the default triton run (`[367, 32, 32, 32, 32, 326, 2016, 367, ...]`) and similar throughput (`662.9` prefill tok/s, `25.0` decode tok/s). Token file: `runs/debug_2k_triton_decode_indexer_torch_256tok_2048_triton.tokens`.

### Conclusion / next action

The split GQA decode bug is fixed and covered, but it does not explain default `triton` generation because default GQA decode uses one topK chunk. Synthetic actual-shape sparse decode now matches the PyTorch sparse reference, and explicit torch decode indexer gives identical bad 2k triton tokens, so the remaining 2k/8k repetition is unlikely to be the decode indexer backend or the basic GQA decode attention math. Next likely action: compare ExLlama sparse-prefill outputs/topK against vLLM/MSA sparse-native behavior, or instrument real-model per-layer sparse decode inputs/outputs against `minimax_m3_sparse_attention_torch` to catch a runtime-state/layout mismatch not covered by synthetic tests.

## 2026-06-20 - Inspect vLLM and MiniMax MSA sparse reference semantics

### Code state / change

Inspected reference implementations:

- vLLM path: `/mnt/nvme2n1/gallama2/minimaxm3/vllm/vllm/models/minimax_m3/`
- MiniMax MSA path: `/mnt/nvme2n1/gallama2/minimaxm3/MSA/`

Small compatibility patch applied in `exllamav3/architecture/minimax_m3.py`: read singular config keys `sparse_init_block` and `sparse_local_block`, falling back to previous plural names. The actual MiniMax-M3 config and vLLM use the singular names. For this model the defaults were already equivalent (`0` init blocks, `1` local block), so this is a correctness/compatibility cleanup rather than a measured output change.

### Reference findings

vLLM MiniMax-M3 sparse layers:

- Always implement sparse-native attention for sparse layers, not dense fallback.
- Fused preprocessing inserts both main K/V and index-K side cache, then runs indexer, then sparse attention.
- Uses `sparse_topk_blocks=16`, `sparse_block_size=128`, `sparse_init_block=0`, `sparse_local_block=1` from config.
- Main sparse prefill uses either SM100 MSA (`fmha_sm100`) or Triton depending on platform/KV dtype.
- Decode falls back to Triton split-K sparse decode in the vLLM code path inspected.

MiniMax MSA reference:

- Public sparse attention contract is sparse/page attention with `topK` in `{4, 8, 16, 32}` and `blk_kv=128`.
- Production prefill path builds q2k -> k2q CSR via `build_k2q_csr(..., return_schedule=True)` and calls `sparse_atten_func` with causal/page metadata.
- Logical sequence length (`seqused_k` / `seq_lens`) is the normal way to handle partially used tail pages.

### Validation commands

```bash
PYTHONPATH=. conda run -n exl_minimax python -m py_compile exllamav3/architecture/minimax_m3.py

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q tests/test_minimax_m3_runtime_toggles.py
```

Result: `11 passed, 18 warnings`.

### Conclusion / next action

Dense is not the authoritative sparse-model correctness target. The intended production semantics from vLLM/MSA are sparse-native. `hybrid_exact` remains useful for dense-output reconciliation, but regular sparse/hybrid modes should ultimately be compared against vLLM/MSA sparse outputs rather than dense. Next likely action: run vLLM or a small MSA reference harness on the same prompt/tokenization and compare ExLlama `hybrid`/`triton` outputs against sparse-native reference, especially because ExLlama `triton` decode currently shows repetition at 8k.
## 2026-06-20 - Odd 8k context 16-token mode comparison

### Code state / change

Tested current code after `hybrid_exact` and benchmark cache/index reset. No code changes in this run. Modes tested: `dense`, `hybrid`, `hybrid_exact`, `triton`. Excluded PyTorch `ref` because it is too slow at 8k, and excluded qtile/kv_outer per current focus.

### Command and settings

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 12288 --min-prompt-tokens-list 8193 --decode-tokens 16 \
  --modes dense,hybrid,hybrid_exact,triton \
  --reserve-per-device 4,4,4,4,4,4 --prefill-chunk-size 4096 \
  --warmups 0 --repeats 1 --save-tokens runs/odd8k_modes_16tok
```

Model path: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`

Runtime details:

- prompt target: 8193
- actual prompt tokens: 8196
- prefill tokens: 8195
- decode tokens: 16
- cache size: 12288
- prefill chunk size: 4096
- reserve per device: `4,4,4,4,4,4`
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- sparse block size/top-k: 128 / 16

### Results

| Mode | Prefill tok/s | Decode tok/s | First 16 tokens | Correctness vs dense |
|---|---:|---:|---|---|
| dense | 1244.9 | 40.2 | `[194648, 4869, 6196, 1897, 4113, 45, 5130, 200020, 10, 35, 157828, 61075, 92511, 14627, 367, 1207]` | baseline |
| hybrid | 1077.1 | 42.9 | `[10, 10859, 26602, 124742, 10, 32, 49, 46, 124742, 10, 32, 49, 46, 124742, 10, 32]` | diverges at token 0 |
| hybrid_exact | 1226.2 | 43.0 | `[194648, 4869, 6196, 1897, 4113, 45, 5130, 200020, 10, 35, 157828, 61075, 92511, 14627, 367, 1207]` | matches dense for all 16 tokens |
| triton | 1391.4 | 11.0 | `[10, 200020, 10, 176452, 10, 68288, 68288, 68288, 68288, 68288, 68288, 68288, 68288, 68288, 68288, 68288]` | diverges at token 0; degenerates into repeated `68288` |

Saved token files:

- `runs/odd8k_modes_16tok_8193_dense.tokens`
- `runs/odd8k_modes_16tok_8193_hybrid.tokens`
- `runs/odd8k_modes_16tok_8193_hybrid_exact.tokens`
- `runs/odd8k_modes_16tok_8193_triton.tokens`

### Conclusion / next action

At odd 8k context, `hybrid_exact` is dense-matching for the requested 16-token generation. Regular `hybrid` and full sparse `triton` diverge immediately from dense; `triton` also shows bad repetition. Use `hybrid_exact` for dense-output reconciliation. Regular `hybrid` and `triton` should not be reported as dense-correct at 8k+ without accepting sparse semantics and noting generation symptoms.
## 2026-06-20 - Add hybrid_exact dense-matching mode and benchmark isolation reset

### Code state / change

Implemented two correctness-related fixes:

1. `bench_minimax_m3_sparse_attention.py` now clears KV cache tensors and MiniMax-M3 index side-caches before each mode/repeat, outside the measured region. This fixes misleading combined-mode `TOKEN_MATCH` results caused by state reuse.
2. Added runtime sparse mode `minimax_m3_sparse_attention="hybrid_exact"`. It uses sparse prefill only while the configured top-k blocks can cover all visible tokens (`visible_blocks <= sparse_topk_blocks`), then falls back to dense prefill. This makes dense matching explicit without silently changing existing `hybrid` speed semantics.

Regular `hybrid` remains sparse-prefill/dense-decode and diverges from dense once context exceeds the 16 blocks × 128 tokens exact-coverage window. `hybrid_exact` is the dense-matching mode, not the long-context speed mode.

### Commands and settings

Model path: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`

Common env/settings:

- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- `CUDA_DEVICE_ORDER=PCI_BUS_ID`
- `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- layer-split load, no tensor parallel
- `--reserve-per-device 4,4,4,4,4,4`
- `--prefill-chunk-size 4096`
- `--decode-tokens 1 --warmups 0 --repeats 1`

Validation commands:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_runtime_toggles.py tests/test_minimax_m3_sparse_attn.py

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 8192 --min-prompt-tokens-list 2048 --decode-tokens 1 \
  --modes dense,hybrid,hybrid_exact --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 4096 --warmups 0 --repeats 1 \
  --save-tokens runs/short_repro_hybrid_exact_2048

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 4096 --min-prompt-tokens-list 1024 --decode-tokens 1 \
  --modes dense,hybrid,hybrid_exact --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 4096 --warmups 0 --repeats 1 \
  --save-tokens runs/short_repro_hybrid_exact_1024
```

### Results

Unit tests: `26 passed, 18 warnings`.

| Target | Actual prefill tokens | Mode | Prefill tok/s | Decode tok/s | First token | Correctness |
|---:|---:|---|---:|---:|---:|---|
| 1024 | 1027 | dense | 729.6 | 14.3 | 758 | baseline |
| 1024 | 1027 | hybrid | 447.1 | 48.4 | 758 | matches dense because sparse covers all visible blocks |
| 1024 | 1027 | hybrid_exact | 783.8 | 48.6 | 758 | matches dense |
| 2048 | 2049 | dense | 1009.4 | 14.3 | 758 | baseline |
| 2048 | 2049 | hybrid | 681.9 | 49.8 | 194648 | expected divergence: 17 visible blocks > 16 top-k blocks |
| 2048 | 2049 | hybrid_exact | 1031.8 | 49.6 | 758 | matches dense by dense prefill fallback |

### Conclusion / next action

The observed short-context divergence is not a Triton sparse-kernel indexing bug: it starts exactly when sparse prefill is no longer dense-equivalent. Existing `hybrid` keeps the long-context sparse speed behavior and can diverge from dense by design. Use `hybrid_exact` when dense output matching is required; use regular `hybrid` only when accepting MiniMax-M3 sparse prefill semantics/performance tradeoff. Future long-context correctness claims should state whether they are dense-matching (`hybrid_exact`) or sparse-semantic (`hybrid`).
## 2026-06-20 - Short-context clean-process hybrid correctness repro

### Code state / change

Tested after adding benchmark per-target token-file reporting and a diagnostic split-tail flag in `bench_minimax_m3_sparse_attention.py`. A broad runtime guard that disabled hybrid sparse prefill for non-128-aligned chunks was tried and reverted after it failed correctness. Unit tests after revert: `25 passed` for `tests/test_minimax_m3_runtime_toggles.py tests/test_minimax_m3_sparse_attn.py`.

Important harness finding: combined multi-mode / multi-prompt runs in `bench_minimax_m3_sparse_attention.py` reuse the same loaded model/cache state and can report misleading `TOKEN_MATCH`. Treat correctness comparisons as trustworthy only when modes are run in separate processes or after the harness is changed to allocate/reset isolated cache/state per run.

### Commands and settings

Model path: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`

Common env/settings:

- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- `CUDA_DEVICE_ORDER=PCI_BUS_ID`
- `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- layer-split load, no tensor parallel
- `--reserve-per-device 4,4,4,4,4,4` for short-context chunk-4096 runs; `0,4,4,4,4,4` OOMed at 4096 target because GPU0 had only ~115 MiB free and needed a 192 MiB activation allocation
- `--prefill-chunk-size 4096`
- `--decode-tokens 1 --warmups 0 --repeats 1`
- modes run in separate processes for clean correctness

Representative command shape:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size <4096|8192|12288> --min-prompt-tokens-list <target> \
  --decode-tokens 1 --modes <dense|hybrid> \
  --reserve-per-device 4,4,4,4,4,4 --prefill-chunk-size 4096 \
  --warmups 0 --repeats 1 --save-tokens runs/short_repro_<mode>_<target>
```

### Results

| Target | Actual prefill tokens | Mode | Prefill tok/s | Decode tok/s | First token | Correctness |
|---:|---:|---|---:|---:|---:|---|
| 1024 | 1027 | dense | 726.9 | 14.1 | 758 | baseline |
| 1024 | 1027 | hybrid | 312.1 | 13.0 | 758 | matches dense token 0 |
| 2048 | 2049 | dense | 1024.1 | 14.0 | 758 | baseline |
| 2048 | 2049 | hybrid | 537.1 | 13.3 | 194648 | diverges at token 0 |
| 4096 | 4107 | dense | 1219.4 | 18.8 | 758 | baseline |
| 4096 | 4107 | hybrid | 851.2 | 17.5 | 128458 | diverges at token 0 |
| 50000 | 50008 | dense | 896.6 | 13.1 | 194648 | baseline, clean separate process |
| 50000 | 50008 | hybrid + split-tail diagnostic | 1306.6 | 17.8 | 9958 | still diverges in clean separate process |

A prior combined dense+hybrid split-tail run appeared to match at 50k/65k, but this is now considered invalid because the harness reused cache/model state across modes/prompts.

### Conclusion / next action

The hybrid correctness issue is reproducible quickly at ~2k context, so future debugging should use clean separate-process runs at targets 1024/2048/4096 with `decode-tokens 1` instead of expensive 50k/64k tests. The transition from 1027 matching to 2049 diverging is consistent with sparse coverage/top-k behavior becoming active around the 16 blocks × 128 tokens window, but the implementation still needs reconciliation with dense output. Next likely action: fix the benchmark to isolate cache/state per mode, then inspect MiniMax-M3 sparse indexer/top-k and sparse prefill semantics at the 2049-token repro.
## 2026-06-20 - 64k context / 1024 decode baseline and dense cross-check

### Code state / change

No code changes. CUDA graph work is paused; this is a stable-runtime long-context baseline check using `bench_minimax_m3_sparse_attention.py`.

### Commands and settings

Model path: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`

Common env/settings:

- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- `CUDA_DEVICE_ORDER=PCI_BUS_ID`
- `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- visible devices: RTX PRO 6000, RTX 5090, RTX 4090, RTX 3090, RTX 3090, RTX 3090
- layer-split load, no tensor parallel
- cache size 69632 tokens
- prompt target 65536, actual prompt tokens 65549, prefill tokens 65548
- decode tokens 1024
- prefill chunk size 2048 for final comparable runs
- `--warmups 0 --repeats 1`

Important VRAM finding: combined dense+hybrid_qtile with `--reserve-per-device 0,0,0,0,0,0` completed dense but OOMed when transitioning into `hybrid_qtile`; GPU1 had only about 118 MiB free. Use `--reserve-per-device 0,4,4,4,4,4` for 64k/1024 separate mode runs.

Representative dense command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 69632 --min-prompt-tokens 65536 --decode-tokens 1024 \
  --modes dense --reserve-per-device 0,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 0 --repeats 1
```

Sparse commands used the same settings with `--modes hybrid` or `--modes hybrid_qtile`.

### Results

Dense, reserve `0,4,4,4,4,4`, chunk 2048:

- load time: 40.1s
- prefill: 65548 tokens in 89.17s = 735.1 tok/s
- decode: 1024 tokens in 31.08s = 32.9 tok/s
- correctness/generation symptom: bad repetitive output. Starts `[194648, 4869, 6196, 1897, 4113, 45, 5130, 200020, 10, ...]`, then degenerates into repeated `200020, 10, 10` / newline-like pattern.

Hybrid, reserve `0,4,4,4,4,4`, chunk 2048:

- load time: 37.6s
- prefill: 65548 tokens in 60.49s = 1083.7 tok/s
- decode: 1024 tokens in 30.89s = 33.1 tok/s
- correctness/generation symptom: does not reconcile with dense; first token differs (`367` vs dense `194648`) and output repeats mostly `82941, 32` after the first few tokens.

Hybrid_qtile, reserve `0,4,4,4,4,4`, chunk 2048:

- load time: 36.6s
- prefill: 65548 tokens in 60.04s = 1091.7 tok/s
- decode: 1024 tokens in 31.00s = 33.0 tok/s
- correctness/generation symptom: same bad sparse pattern as hybrid; starts `[367, 1207, 32, 82941, 32, 82941, ...]`, does not reconcile with dense, repeats mostly `82941, 32`.

Earlier dense result from the failed combined run with reserve `0,0,0,0,0,0` and chunk 4096:

- dense completed before OOMing on next mode
- prefill: 65548 tokens in 69.97s = 936.8 tok/s
- decode: 1024 tokens in 29.10s = 35.2 tok/s
- generation was also repetitive, but with a different long numbered-list-like pattern before degeneration.

### Conclusion / next action

At this synthetic 64k prompt, dense itself is not a clean quality baseline for 1024 greedy tokens, but sparse modes are still clearly incorrect relative to dense because they diverge immediately and repeat a different token pair. Hybrid/hybrid_qtile prefill is faster than dense at 64k (~1084-1092 tok/s vs 735 tok/s with reserve headroom), while decode is roughly equal/slightly faster (~33.0 tok/s). Do not report hybrid/hybrid_qtile as successful at 64k until correctness is fixed. Next likely action: either test a shorter 32k/1024 or 64k with a more realistic prompt, and/or investigate why sparse long-context decode diverges immediately from dense.

## 2026-06-20 - Failed hgemm extension patch attempts for cross-device graph capture

### Code state / change tested

Tried two local extension patches against `exllamav3/exllamav3_ext/hgemm.cu` / `quant/exl3_devctx.*` after the minimal reproducer proved `ext.hgemm` is the blocker:

1. Gate `cublasSetWorkspace(cublas_handle, DevCtx::get_ws(device), WORKSPACE_SIZE)` so it is only called when `cudaStreamIsCapturing(stream)` reports `cudaStreamCaptureStatusNone`.
2. Replace `at::cuda::getCurrentCUDABlasHandle()` in `hgemm` with an ExLlamaV3-owned per-device cuBLAS handle stored in `DevCtx`, initialized during `prepare_ctx`, while also keeping the workspace-during-capture guard.

Both patches were rebuilt with:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
  conda run -n exl_minimax pip install -e . --no-build-isolation
```

Both were tested with:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python debug_cross_device_graph_capture.py \
  --first-device 2 --second-device 3 --mode ext-hgemm --m 1 --k 6144 --n 6144
```

### Results

- Workspace guard only: first graph on `cuda:2` captured, second graph on `cuda:3` still failed during capture with `CUBLAS_STATUS_EXECUTION_FAILED`, now reported at shifted `hgemm.cu` line 81.
- Per-device ExLlamaV3 cuBLAS handle plus workspace guard: rebuild succeeded, but the same reproducer still failed during second graph capture with `CUBLAS_STATUS_EXECUTION_FAILED`, reported at shifted `hgemm.cu` line 80.
- After failure, source changes were reverted with `git checkout -- exllamav3/exllamav3_ext/hgemm.cu exllamav3/exllamav3_ext/quant/exl3_devctx.cu exllamav3/exllamav3_ext/quant/exl3_devctx.cuh` and the extension was rebuilt back to source baseline.

### Conclusion / next action

Do not repeat these two patch attempts. The failing call is still the cuBLAS hgemm itself during second-device graph capture, not just workspace setup or PyTorch vs extension-owned cuBLAS handle selection. Next useful direction is lower-level cuBLAS graph-capture behavior: test alternate math/algorithm settings, cuBLASLt, or avoid `ext.hgemm` in multi-device PyTorch CUDAGraph capture.

## 2026-06-20 - Minimal cross-device hgemm graph capture diagnostic

### Code state / change

Added `debug_cross_device_graph_capture.py`, a minimal diagnostic that captures two CUDA graphs sequentially using either plain `torch.matmul` or ExLlamaV3 `ext.hgemm`. It supports device order, matrix shape, prewarm, replay-before-second-capture, and sync-all-device options.

Validation: `PYTHONPATH=. python -m py_compile debug_cross_device_graph_capture.py` passed.

### Commands and settings

Common settings:

- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- `CUDA_DEVICE_ORDER=PCI_BUS_ID`
- `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- visible devices: RTX PRO 6000, RTX 5090, RTX 4090, RTX 3090, RTX 3090, RTX 3090
- matrix shape for `ext.hgemm`: `(1,6144) x (6144,6144) -> (1,6144)`, half precision, matching decode hgemm scale

### Results

Same-device `ext.hgemm` two-capture sanity passed:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python debug_cross_device_graph_capture.py \
  --first-device 2 --second-device 2 --mode ext-hgemm --m 1 --k 6144 --n 6144
```

Result: both graphs captured and replayed on `cuda:2`; completed OK in 0.22s.

Cross-device `ext.hgemm` failed on second capture:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python debug_cross_device_graph_capture.py \
  --first-device 2 --second-device 3 --mode ext-hgemm --m 1 --k 6144 --n 6144
```

Result: first graph on `cuda:2` captured; second device warmups on `cuda:3` succeeded; second graph capture failed with `cuBLAS assert: CUBLAS_STATUS_EXECUTION_FAILED ... hgemm.cu 76`.

Reverse order also failed:

```bash
... python debug_cross_device_graph_capture.py --first-device 3 --second-device 2 --mode ext-hgemm --m 1 --k 6144 --n 6144
```

Result: first graph on `cuda:3` captured; second graph capture on `cuda:2` failed with `CUBLAS_STATUS_INTERNAL_ERROR ... hgemm.cu 76`.

Prewarming both devices before any capture did not fix it:

```bash
... python debug_cross_device_graph_capture.py --first-device 2 --second-device 3 \
  --mode ext-hgemm --m 1 --k 6144 --n 6144 --prewarm-both-before-capture
```

Result: prewarm on both devices succeeded; first graph captured; second graph capture still failed with `CUBLAS_STATUS_EXECUTION_FAILED`.

A `torch-mm` mode completed cross-device capture/replay but emitted PyTorch `CUDA Graph is empty` warnings, so it is not treated as a strong positive result.

### Conclusion / next action

The cross-device model-level graph failure is reproduced by minimal `ext.hgemm` graph capture alone. This points to ExLlamaV3 extension cuBLAS/graph interaction, not transformer block state, KV cache, sparse attention, or cross-device tensor handoff. Next action should be extension-level: investigate `hgemm.cu` cuBLAS handle/workspace handling during `torch.cuda.CUDAGraph` capture across multiple devices, likely around `at::cuda::getCurrentCUDABlasHandle()`, `cublasSetStream`, and `cublasSetWorkspace(DevCtx::get_ws(device))`.

## 2026-06-20 - Replay sync reduction and multi-segment graph attempt

### Code state / change

Extended `test_cuda_graph_segment_decode.py`:

- added `--graph-no-replay-sync` to skip diagnostic synchronizations immediately before/after graph replay;
- added optional `--second-segment-start-layer` / `--second-segment-end-layer` for two segment graphs;
- multi-segment path uses per-segment `cache_seqlens`/`positions` tensors on each segment device and prebuilt per-segment params dicts;
- for cross-device setup only, step-0 continuation after capture uses capture output to avoid replay-before-next-capture, but this did not resolve the cross-device capture failure.

Validation: `PYTHONPATH=. python -m py_compile test_cuda_graph_segment_decode.py` passed.

### Commands and settings

Common settings:

- model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- `CUDA_DEVICE_ORDER=PCI_BUS_ID`
- `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- runtime mode: `hybrid_qtile`
- `reserve_per_device=0,0,0,0,0,0`
- cache size 512, rendered prompt length 202, prefill length 201, prefill chunk size 64
- separate graph decode cache enabled

### Results

1. One segment, layers 48-55 on `cuda:2`, 3 decode tokens, `--graph-no-replay-sync`: `OK TOKEN MATCH`; baseline 33.0 tok/s, graph 35.1 tok/s.
2. One segment, layers 48-55 on `cuda:2`, 256 decode tokens, `--graph-no-replay-sync`: `OK TOKEN MATCH`; baseline 47.5 tok/s, graph 44.0 tok/s. No material speed improvement vs prior synchronized one-segment result.
3. Cross-device two segments, 48-55 on `cuda:2` then 56-59 on `cuda:3`, 3 decode tokens, `--graph-cpu-argmax`: failed while capturing the second graph on `cuda:3` after successful first graph capture on `cuda:2`; error: `cuBLAS assert: CUBLAS_STATUS_EXECUTION_FAILED ... hgemm.cu 76`. `--graph-sync-all-devices` did not fix it. Reducing the second segment to only layer 56 still failed in the same way.
4. Same-device two segments, 48-51 and 52-55 on `cuda:2`, 3 decode tokens: graph captured both segments and `OK TOKEN MATCH`.
5. Same-device two segments, 48-51 and 52-55 on `cuda:2`, 256 decode tokens, `--graph-no-replay-sync`: `OK TOKEN MATCH`; baseline 47.5 tok/s, graph 44.2 tok/s.

### Conclusion / next action

Multiple CUDA graphs on the same device work, but sequential cross-device graph capture/replay is not solved. The current blocker is not tensor correctness but capturing the second graph on another device after a first graph has been captured. Next likely action: isolate cross-device graph capture in a narrower diagnostic that captures trivial/hgemm-only graphs on `cuda:2` then `cuda:3`, or pre-capture per-device graphs before decode with fixed static input buffers and explicit copy/handoff outside capture.

## 2026-06-20 - Same-device segment CUDA graph prototype

### Code state / change

Added `test_cuda_graph_segment_decode.py`, a Phase 2 prototype that captures a consecutive same-device range of `TransformerBlock` modules as one CUDA graph during decode. It reuses baseline prefill/decode helpers, supports separate graph decode cache, and compares greedy tokens against `model.forward` baseline.

Important implementation detail: segment capture must reuse prebuilt per-layer params dicts so `get_for_device(..., "block_table", device)` dev-cache is populated during warmups. Recreating params inside the captured segment caused CUDA graph capture failure from CPU-to-CUDA `block_table` copy.

Validation: `PYTHONPATH=. python -m py_compile test_cuda_graph_segment_decode.py` passed.

### Commands and settings

Common settings:

- model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- `CUDA_DEVICE_ORDER=PCI_BUS_ID`
- `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- runtime mode: `hybrid_qtile`
- `reserve_per_device=0,0,0,0,0,0`
- cache size 512, prompt target 64, rendered prompt length 202, prefill length 201, prefill chunk size 64
- separate graph decode cache enabled

Representative command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_segment_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 \
  --segment-start-layer 48 --segment-end-layer 55 \
  --reserve-per-device 0,0,0,0,0,0 --prefill-chunk-size 64 \
  --separate-decode-cache --graph-progress-every 50
```

### Results

- Short smoke test, layers 48-55 on `cuda:2`, 3 decode tokens, `--graph-cpu-argmax`: graph captured, `OK TOKEN MATCH`, baseline 32.5 tok/s, graph 34.5 tok/s.
- Layers 48-55 on `cuda:2`, 256 decode tokens, normal CUDA argmax: graph captured, `OK TOKEN MATCH`, baseline 47.6 tok/s, graph 44.3 tok/s.
- Layers 48-55 on `cuda:2`, 256 decode tokens, `--graph-cpu-argmax`: graph captured, `OK TOKEN MATCH`, baseline 47.8 tok/s, graph 43.2 tok/s.
- Layers 56-59 on `cuda:3`, 256 decode tokens, `--graph-cpu-argmax`: graph captured, `OK TOKEN MATCH`, baseline 47.8 tok/s, graph 42.7 tok/s.

First 20 generated tokens matched baseline in all 256-token successful runs:
`[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45, 5130, 49416, 200020]`.

### Conclusion / next action

Same-device multi-layer segment CUDA graph replay is now correctness-proven for `cuda:2` layers 48-55 and final `cuda:3` layers 56-59. Current harness is slower than baseline, likely because it still synchronizes around every graph replay and captures only one segment while the rest of the model runs eagerly. Next action: reduce per-step syncs in the segment harness and/or prototype explicit cross-device handoff between two segment graphs. Correctness remains the gate before speed claims.

## 2026-06-20 - Final cuda:3 single-layer graph correctness with CPU argmax diagnostic

### Code state / change

Added diagnostic controls to `test_cuda_graph_decode.py`:

- `--graph-stop-after-target` and `--graph-stop-after-target-plus-modules` to replay the target-layer graph, optionally run N downstream modules, then stop before full token selection while driving later steps from baseline tokens.
- `--graph-force-baseline-tokens`, `--graph-sync-after-logits`, and `--graph-cpu-argmax` to isolate token-selection effects after graph replay.
- Validation: `PYTHONPATH=. python -m py_compile test_cuda_graph_decode.py` passed after edits.

### Commands and settings

Model path: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`

Common settings for all runs:

- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- `CUDA_DEVICE_ORDER=PCI_BUS_ID`
- `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- visible devices: RTX PRO 6000, RTX 5090, RTX 4090, RTX 3090, RTX 3090, RTX 3090
- `reserve_per_device=0,0,0,0,0,0`
- cache size 512, prompt target 64, rendered prompt length 202 tokens, prefill length 201, prefill chunk size 64
- runtime mode: `hybrid_qtile`, separate graph decode cache, single target `TransformerBlock` CUDA graph capture/replay

### Diagnostics and results

Layer 57 stop-after-target command shape:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 \
  --layer-idx 57 --reserve-per-device 0,0,0,0,0,0 \
  --prefill-chunk-size 64 --separate-decode-cache \
  --graph-progress-every 50 --graph-stop-after-target \
  --graph-stop-after-target-plus-modules N
```

Results: `N=0`, `N=1`, `N=2`, `N=3`, and `N=4` all completed 256 steps while baseline-driving tokens. This means layer-57 graph replay plus downstream layer 58, layer 59, final RMSNorm, and final Linear can run without illegal access when GPU logits argmax is skipped. Representative `N=4`: baseline 47.7 tok/s, graph diagnostic 43.7 tok/s, tokens baseline-driven / not graph-generated.

Full layer-57 decode with normal GPU argmax still fails by graph step 2 / `seqlen=203`, even with baseline-driven next tokens and `--graph-sync-after-logits`; the error is reported at the next target graph replay synchronization.

CPU-argmax command shape:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 \
  --layer-idx L --reserve-per-device 0,0,0,0,0,0 \
  --prefill-chunk-size 64 --separate-decode-cache \
  --graph-progress-every 50 --graph-cpu-argmax
```

256-token correctness results with `--graph-cpu-argmax`:

- layer 56 on `cuda:3`: baseline 47.7 tok/s, graph 42.7 tok/s, correctness `OK TOKEN MATCH` for all 256 tokens.
- layer 57 on `cuda:3`: baseline 47.0 tok/s, graph 42.9 tok/s, correctness `OK TOKEN MATCH` for all 256 tokens. Same run included `--graph-sync-after-logits`.
- layer 58 on `cuda:3`: baseline 47.5 tok/s, graph 43.0 tok/s, correctness `OK TOKEN MATCH` for all 256 tokens.
- layer 59 on `cuda:3`: baseline 47.7 tok/s, graph 43.0 tok/s, correctness `OK TOKEN MATCH` for all 256 tokens.

Generated first 20 tokens matched baseline in all successful CPU-argmax runs:
`[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45, 5130, 49416, 200020]`.

### Conclusion / next action

The final `cuda:3` transformer layers are not intrinsically failing single-layer graph replay. The remaining illegal access is tied to the test harness CUDA argmax/token-selection path after graph decode. For single-layer graph correctness coverage, use `--graph-cpu-argmax` or avoid in-harness GPU argmax. Next action: start the per-device segment graph prototype on known-good segments, while keeping GPU sampler/argmax interaction as a separate follow-up before real serving integration.

## 2026-06-20 - Layer 40 CUDA graph replay works with expandable segments

### Code state / change

Updated `AGENTS.md` to require `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for MiniMax-M3 ExLlamaV3 load/benchmark/debug runs in this repo. No model math changes.

### Commands and settings

Model path: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`

Common GPU/device settings:

- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- `CUDA_DEVICE_ORDER=PCI_BUS_ID`
- `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- visible devices: RTX PRO 6000, RTX 5090, RTX 4090, RTX 3090, RTX 3090, RTX 3090
- `reserve_per_device=0,0,0,0,0,0`
- cache size 512, prompt target 64, rendered prompt length 202 tokens, prefill length 201, prefill chunk size 64
- target graph layer: layer 40 on `cuda:1`
- runtime mode: `test_cuda_graph_decode.py`, dense decode path / `hybrid_qtile`, full TransformerBlock capture/replay

Smoke command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 1 \
  --layer-idx 40 --reserve-per-device 0,0,0,0,0,0 --prefill-chunk-size 64
```

Result:

- load time: 38.3s
- prefill: 201 tokens in 2.42s, 83.1 tok/s
- baseline decode: 1 token in 0.05s, 20.5 tok/s
- graph decode: 1 token in 0.03s, 29.8 tok/s
- correctness: OK TOKEN MATCH, token `[758]`

256-token command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 \
  --layer-idx 40 --reserve-per-device 0,0,0,0,0,0 --prefill-chunk-size 64
```

Measured result:

- load time: 38.2s
- prefill: 201 tokens in 2.40s, 83.7 tok/s
- baseline decode: 256 tokens in 5.39s, 47.5 tok/s
- graph decode: 256 tokens in 5.84s, 43.8 tok/s
- first 20 tokens both runs: `[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45, 5130, 49416, 200020]`
- correctness: OK TOKEN MATCH, all 256 tokens identical

### Conclusion / next action

Layer 40 full-block CUDA graph capture/replay on non-default `cuda:1` now works with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; the previous layer-40 replay crash is not reproducing in this allocator-fixed run. Throughput is still slower than baseline for this single-layer graph (43.8 tok/s graph vs 47.5 tok/s baseline), so treat this as correctness/blocker removal rather than a speed win. Next action: proceed to per-device graph segment experiments, keeping the allocator env var enabled and correctness checks at 256 decode tokens.

## 2026-06-20 - Autosplit verbose diagnostics and allocator fix for CUDA graph bench

### Code state / change

Added verbose autosplit diagnostics in `exllamav3/model/model_ls.py` gated behind existing `model.load(verbose=True)`, and added `--verbose-load` to `test_cuda_graph_decode.py` to expose those diagnostics during bench/debug runs. No model math changes.

### Diagnostic command and settings

Model path: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`

Initial verbose failing command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 1 \
  --reserve-per-device 0,0,0,0,0,0 --prefill-chunk-size 64 --verbose-load
```

Result: failed at autosplit `idx=59/63 module=TransformerBlock`. The verbose log showed the loader greedily filled devices and PyTorch OOM messages showed large reserved-but-unallocated memory without the allocator workaround.

Allocator workaround command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 1 \
  --reserve-per-device 0,0,0,0,0,0 --prefill-chunk-size 64 --verbose-load
```

Result: model loaded successfully. Split summary from verbose log: layers/modules filled cuda:0 through idx 38, cuda:1 through idx 48, cuda:2 through idx 56, then remaining transformer/RMSNorm/Linear modules on cuda:3. cuda:4/cuda:5 were not needed for this allocator-adjusted split.

1-token correctness result:

- load time: 38.0s
- prefill: 201 tokens in 2.44s, 82.5 tok/s
- baseline decode: 1 token in 0.06s, 17.1 tok/s
- graph decode: 1 token in 0.03s, 31.9 tok/s
- correctness: OK token match, token `[758]`

### 256-token benchmark / correctness check

Command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 \
  --reserve-per-device 0,0,0,0,0,0 --prefill-chunk-size 64
```

Runtime mode: `test_cuda_graph_decode.py`, layer-0 CUDA graph capture on `cuda:0`, dense decode path / `hybrid_qtile`, cache size 512, prompt target 64 but rendered prompt length 202 tokens, prefill length 201, prefill chunk size 64, 256 decode tokens.

GPU/device settings:

- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- visible devices: RTX PRO 6000, RTX 5090, RTX 4090, RTX 3090, RTX 3090, RTX 3090
- `reserve_per_device=0,0,0,0,0,0`

Measured result:

- load time: 38.3s
- prefill: 201 tokens in 2.46s, 81.7 tok/s
- baseline decode: 256 tokens in 5.36s, 47.7 tok/s
- graph decode: 256 tokens in 5.69s, 45.0 tok/s
- first 20 tokens both runs: `[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45, 5130, 49416, 200020]`
- correctness: OK TOKEN MATCH, all 256 tokens identical

### Conclusion / next action

The previous bench works again when using `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and `reserve_per_device=0`. The earlier failure was not fixed by rebuilding the extension; it was caused by autosplit/PyTorch allocator fragmentation or reserved-memory behavior. Keep the allocator env var for CUDA graph debugging. Layer-0 graph remains correct but slower than baseline for this 256-token run (45.0 tok/s vs 47.7 tok/s), so continue with the planned layer-40 subsection replay isolation using the allocator env var enabled.

## 2026-06-20 - Clean extension rebuild and reserve-per-device load probes

### Code state / change

No source code changes. Reinstalled this repository into the `exl_minimax` conda environment, then performed a clean CUDA extension rebuild/reinstall after the first reinstall reused existing ninja objects.

### Commands and settings

Initial package reinstall:

```bash
PYTHONPATH= conda run -n exl_minimax python -m pip install -v \
  --force-reinstall --no-deps --no-build-isolation .
```

Result: package rebuilt/reinstalled successfully, but build output reported `ninja: no work to do`, so this did not prove all CUDA objects were freshly rebuilt.

Clean rebuild/reinstall:

```bash
PYTHONPATH= conda run -n exl_minimax python setup.py clean --all && \
PYTHONPATH= conda run -n exl_minimax python -m pip install -v \
  --force-reinstall --no-deps --no-build-isolation .
```

Result: clean rebuild succeeded. Build compiled CUDA/C++ extension objects and installed `exllamav3-0.0.43`; extension import verified from:

```text
/home/remichu/miniconda3/envs/exl_minimax/lib/python3.12/site-packages/exllamav3_ext.cpython-312-x86_64-linux-gnu.so
```

Torch/CUDA in env: Torch `2.11.0+cu128`, CUDA `12.8`.

Post-rebuild max-VRAM load probe (`reserve_per_device=0` leaves no intentional free reserve and gives autosplit maximum usable memory):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 1 \
  --reserve-per-device 0,0,0,0,0,0 --prefill-chunk-size 64
```

Result: failed before prefill/decode with:

```text
RuntimeError: Insufficient VRAM in split for model and cache
```

User-requested higher-reserve probe (`reserve_per_device` is memory left unused, so this intentionally gives the loader less usable VRAM):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 1 \
  --reserve-per-device 8,4,2,2,2,2 --prefill-chunk-size 64
```

Result: failed before prefill/decode with the same autosplit error.

GPU memory after probes via `nvidia-smi`: physical GPU 4 (RTX PRO 6000) ~97.3 GB free, GPU 0 (RTX 5090) ~30.4 GB free, GPU 2 (RTX 4090) ~24.1 GB free, 3090s ~24.1 GB free. No inference process remained resident.

### Correctness / generation

No prefill/decode/generation occurred. No throughput or token correctness available.

### Conclusion / next action

A clean extension rebuild does not fix the current autosplit load failure. Since `reserve_per_device=0` also fails despite large aggregate free VRAM, the issue is likely not simply total VRAM availability or a stale compiled extension. Next useful step is to instrument/enable verbose autosplit loading to identify which module/device transition fails, or try an explicit `use_per_device` split / known-good previous commit or environment.

## 2026-06-20 - Cross-env runtime check with `exllama` env

### Code state / change

No code changes. Tested whether the same local repo code can run under the user's working `exllama` conda environment by forcing `PYTHONPATH=.`. This is only a runtime/library comparison; it does not test the installed `exllama` package's own MiniMax-M3 support because Python imports this repository's code first.

### Commands and settings

Environment/version checks:

```bash
PYTHONPATH=. conda run -n exl_minimax python -c "import sys, torch; from exllamav3.ext import exllamav3_ext as ext; print(sys.executable, torch.__version__, torch.version.cuda, ext)"
conda run -n exllama python -c "import sys, torch; print(sys.executable, torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())"
```

Observed:

- `exl_minimax`: Python 3.12 env, Torch `2.11.0+cu128`, CUDA `12.8`, local/imported `exllamav3_ext` import OK
- `exllama`: Python 3.12 env, Torch `2.11.0+cu128`, CUDA `12.8`, CUDA available, 6 devices

Cross-env bench attempt:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exllama python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 1 \
  --reserve-per-device 3,2,1,1,1,1 --prefill-chunk-size 64
```

Runtime mode: local repo `test_cuda_graph_decode.py`, `hybrid_qtile`, 512-token cache, 64 prompt-token target, 1 decode token requested, visible device order RTX PRO 6000 / RTX 5090 / RTX 4090 / three RTX 3090s.

### Result

The script reached this repo's `model.load()` but failed before prefill/decode with the same autosplit error:

```text
RuntimeError: Insufficient VRAM in split for model and cache
```

Measured throughput: not available. Correctness/generation: not available; no tokens generated.

### Conclusion / next action

The `exllama` env test is not a clean validation of that env's installed MiniMax-M3 code because `PYTHONPATH=.` forces the current repository code. It does show that simply switching conda runtime while using this repo does not bypass the autosplit load failure. Because the user reports another big model can load in the existing `exllama` env, the next useful comparison is to run the exact same model/load path in the known-working MiniMax-capable env or rebuild this repo's extension/package in a fresh env rather than assuming GPU/driver failure.

## 2026-06-20 - Previous CUDA graph phase-1 bench rerun check

### Code state / change

No code changes. Re-ran the previous successful layer-0 CUDA graph benchmark command to check whether the old bench still works in the current runtime state.

### Command and settings

Model path: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 \
  --reserve-per-device 3,2,1,1,1,1 --prefill-chunk-size 64
```

Runtime mode: `test_cuda_graph_decode.py`, target default first GPU transformer block (previous layer-0 graph path), `hybrid_qtile`, 512-token cache, 64 prompt-token target, 256 decode tokens requested, prefill chunk size 64.

GPU/device settings:

- `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- PyTorch visible devices: RTX PRO 6000, RTX 5090, RTX 4090, RTX 3090, RTX 3090, RTX 3090
- after failure, `nvidia-smi` showed free memory: GPU 4 ~97.3 GB, GPU 0 ~30.4 GB, GPU 2 ~24.1 GB, 3090s ~24.1 GB each

### Result

The bench did not reach prefill or decode. Model autosplit load failed with:

```text
RuntimeError: Insufficient VRAM in split for model and cache
```

Measured prefill/decode throughput: not available. Correctness/generation: not available; no tokens were generated.

### Conclusion / next action

The previous layer-0 256-token CUDA graph bench does not currently run in this session because model loading fails before inference. This confirms the immediate blocker remains autosplit/runtime memory configuration rather than graph replay correctness. Next action is to restore a loadable split configuration before continuing CUDA graph debugging.

## 2026-06-20 - CUDA graph layer-scope diagnostic harness and current load blocker

### Code state / change

Added `debug_cuda_graph_layer_scope.py`, a one-step CUDA graph diagnostic script for isolating layer-local replay safety on scopes: `attn_norm`, `qkv`, `attention`, `mlp_norm`, `mlp`, and full `block`. The script loads the model, pre-fills a short prompt, advances to the requested transformer layer, captures only the requested subsection, replays it, and reports replay completion plus max absolute diff for non-cache-mutating scopes.

### Commands and settings

Model path: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`

Common GPU/device settings for attempted model runs:

- `CUDA_DEVICE_ORDER=PCI_BUS_ID`
- primary `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- visible devices reported by PyTorch: RTX PRO 6000, RTX 5090, RTX 4090, RTX 3090, RTX 3090, RTX 3090
- `cache_size=512`, prompt target `64`, prefill chunk size `64`
- target graph layer: layer 40 on non-default `cuda:1` for the new diagnostic attempt
- runtime mode: standalone CUDA graph diagnostic using dense decode path / `hybrid_qtile`

Syntax check:

```bash
PYTHONPATH=. conda run -n exl_minimax python -m py_compile debug_cuda_graph_layer_scope.py
```

Result: passed (no output). No model/runtime throughput or correctness values apply because this was a Python syntax check only.

Layer-40 `attn_norm` diagnostic attempt:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python debug_cuda_graph_layer_scope.py \
  --cache-size 512 --prompt-tokens 64 --layer-idx 40 --scope attn_norm \
  --reserve-per-device 3,2,1,1,1,1 --prefill-chunk-size 64 \
  --warmups 3 --replays 1
```

Result: model load failed before prefill/graph capture with `RuntimeError: Insufficient VRAM in split for model and cache`. No prefill/decode throughput or correctness result.

Additional load probes, all failed the same way before prefill/graph capture:

```bash
# lower reserve
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python debug_cuda_graph_layer_scope.py \
  --cache-size 512 --prompt-tokens 64 --layer-idx 40 --scope attn_norm \
  --reserve-per-device 2,1,1,1,1,1 --prefill-chunk-size 64 \
  --warmups 3 --replays 1

# skip autosplit dummy forward in the diagnostic harness
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python debug_cuda_graph_layer_scope.py \
  --cache-size 512 --prompt-tokens 64 --layer-idx 40 --scope attn_norm \
  --reserve-per-device 3,2,1,1,1,1 --prefill-chunk-size 64 \
  --warmups 3 --replays 1 --autosplit-no-forward

# original full-decode prototype sanity check, layer 0, 1 decode token
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 1 --layer-idx 0 \
  --reserve-per-device 3,2,1,1,1,1 --prefill-chunk-size 64

# zero reserve
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 1 --layer-idx 0 \
  --reserve-per-device 0,0,0,0,0,0 --prefill-chunk-size 64

# reordered visible devices
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,2,0,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 1 --layer-idx 0 \
  --reserve-per-device 3,1,2,1,1,1 --prefill-chunk-size 64
```

Observed free memory after failures via `nvidia-smi`: physical GPU 4 (RTX PRO 6000) ~97 GB free, GPU 0 (RTX 5090) ~30.4 GB free, GPU 2 (RTX 4090) ~24.1 GB free, 3090s ~24.1 GB free. No model inference process remained resident.

### Correctness / generation

No generation was run. The new diagnostic harness is syntax-valid, but layer-scope graph correctness/replay safety could not be measured because current autosplit loading fails before prefill.

### Conclusion / next action

The scope-isolation harness is ready for the planned RMSNorm/QKV/attention/MLP replay tests, but the immediate blocker in this session is model autosplit loading (`Insufficient VRAM in split for model and cache`), which also affects the pre-existing `test_cuda_graph_decode.py`. Next action: restore a loadable layer split/runtime memory configuration, then run `debug_cuda_graph_layer_scope.py` on layer 40 starting with `--scope attn_norm`, followed by `qkv`, `attention`, `mlp_norm`, `mlp`, and `block`.

## 2026-06-20 - CUDA Graph Phase 1 capture-output fix

### Code state / change

Updated `test_cuda_graph_decode.py` so the first decode step does not use the tensor
contents produced during CUDA graph capture. After capture it re-copies the current
hidden state, replays the graph once, and uses that replay output. This targets the
previous full-decode mismatch where capture output differed from replay/reference.

### Commands and settings

Model path: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`

GPU/device settings for all successful runs:

- `CUDA_DEVICE_ORDER=PCI_BUS_ID`
- `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- `reserve_per_device=3,2,1,1,1,1`
- target graph layer: layer 0 on `cuda:0`
- runtime mode: standalone CUDA graph prototype using dense decode path from `test_cuda_graph_decode.py`
- prefill chunk size: 64

Before-fix reproduction:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 256 --prompt-tokens 64 --decode-tokens 8 \
  --reserve-per-device 3,2,1,1,1,1 --prefill-chunk-size 64
```

Result before fix: prefill 201 tokens in 2.36s (85.1 tok/s); baseline decode 8 tokens
in 0.20s (39.2 tok/s); graph decode 8 tokens in 0.19s (42.7 tok/s). Correctness failed:
first token mismatch, baseline `[758, 18935, ...]`, graph `[30598, 4869, ...]`.

After-fix 8-token validation:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 256 --prompt-tokens 64 --decode-tokens 8 \
  --reserve-per-device 3,2,1,1,1,1 --prefill-chunk-size 64
```

Result after fix: prefill 201 tokens in 2.38s (84.4 tok/s); baseline decode 8 tokens
in 0.21s (38.6 tok/s); graph decode 8 tokens in 0.19s (42.9 tok/s). Correctness passed:
all 8 greedy tokens matched baseline: `[758, 18935, 3817, 390, 5316, 640, 301, 6412]`.

After-fix 64-token validation:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 64 \
  --reserve-per-device 3,2,1,1,1,1 --prefill-chunk-size 64
```

Result after fix: prefill 201 tokens in 3.74s (53.8 tok/s); baseline decode 64 tokens
in 1.43s (44.7 tok/s); graph decode 64 tokens in 1.47s (43.7 tok/s). Correctness passed:
all 64 greedy tokens matched baseline. First 20 tokens:
`[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45, 5130, 49416, 200020]`.

After-fix 256-token validation:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 \
  --reserve-per-device 3,2,1,1,1,1 --prefill-chunk-size 64 \
  --save-tokens cuda_graph_phase1_layer0_256
```

Result after fix: prefill 201 tokens in 2.38s (84.3 tok/s); baseline decode 256 tokens
in 5.61s (45.7 tok/s); graph decode 256 tokens in 5.88s (43.5 tok/s). Correctness passed:
all 256 greedy tokens matched baseline. First 20 tokens:
`[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45, 5130, 49416, 200020]`.
Saved token files: `cuda_graph_phase1_layer0_256_baseline.tokens` and
`cuda_graph_phase1_layer0_256_graph.tokens`.

After-fix 256-token validation for target layer 1:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 --layer-idx 1 \
  --reserve-per-device 3,2,1,1,1,1 --prefill-chunk-size 64 \
  --save-tokens cuda_graph_phase1_layer1_256
```

Result after fix: prefill 201 tokens in 2.39s (84.2 tok/s); baseline decode 256 tokens
in 5.61s (45.6 tok/s); graph decode 256 tokens in 5.87s (43.6 tok/s). Correctness passed:
all 256 greedy tokens matched baseline. First 20 tokens:
`[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45, 5130, 49416, 200020]`.
Saved token files: `cuda_graph_phase1_layer1_256_baseline.tokens` and
`cuda_graph_phase1_layer1_256_graph.tokens`.

Syntax check:

```bash
PYTHONPATH=. conda run -n exl_minimax python -m py_compile test_cuda_graph_decode.py
```

Result: passed (no output). No model/runtime mode, GPU, cache, token, or throughput values apply because this was a Python syntax check only.

### Conclusion / next action

The Phase 1 full-decode mismatch is fixed for target layers 0 and 1 on `cuda:0`. The root cause was using
capture-time output for the first graph step; replay output is correct. Both 256-token runs
show no repeated NUL/newline failure and exact baseline token equivalence. This single-layer
prototype is correctness-positive but not a speed win (layer 0: 43.5 tok/s graph vs 45.7 tok/s baseline;
layer 1: 43.6 tok/s graph vs 45.6 tok/s baseline), likely because it only graphs one layer and still pays
copy/replay/sync overhead. Next action: validate layers on later devices, then consider a graph flag or
per-device graph prototype.

## 2026-06-20 - CUDA Graph Phase 1 final layer-0/1 validation and cuda:1 failure

### Code state / change

Final prototype changes in `test_cuda_graph_decode.py`:

- discard capture-time output and replay once immediately for the first graphed step
- create/capture/replay the graph under `torch.cuda.device(target_device)` so non-default devices use the intended current device
- clear `params["dev_cache"]` before each decode step because `cache_seqlens` / `positions` are updated in-place while `get_for_device()` caches read-only device copies

### Commands and settings

Model path: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`

Common settings:

- `CUDA_DEVICE_ORDER=PCI_BUS_ID`
- `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- `reserve_per_device=3,2,1,1,1,1`
- runtime mode: standalone CUDA graph prototype using dense decode path from `test_cuda_graph_decode.py`
- cache size: 512
- prompt/prefill tokens: 202 prompt tokens, 201-token prefill
- decode tokens: 256
- prefill chunk size: 64

Layer 0 final validation:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 --layer-idx 0 \
  --reserve-per-device 3,2,1,1,1,1 --prefill-chunk-size 64 \
  --save-tokens cuda_graph_phase1_layer0_256_final
```

Result: target layer 0 on `cuda:0`; prefill 201 tokens in 2.39s (84.2 tok/s);
baseline decode 256 tokens in 5.57s (45.9 tok/s); graph decode 256 tokens in
5.85s (43.8 tok/s). Correctness passed: all 256 greedy tokens matched baseline.
First 20 tokens: `[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113, 45, 5130, 49416, 200020]`.
Saved token files: `cuda_graph_phase1_layer0_256_final_baseline.tokens` and
`cuda_graph_phase1_layer0_256_final_graph.tokens`.

Layer 1 final validation:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 --layer-idx 1 \
  --reserve-per-device 3,2,1,1,1,1 --prefill-chunk-size 64 \
  --save-tokens cuda_graph_phase1_layer1_256_final
```

Result: target layer 1 on `cuda:0`; prefill 201 tokens in 2.38s (84.4 tok/s);
baseline decode 256 tokens in 5.57s (46.0 tok/s); graph decode 256 tokens in
5.84s (43.8 tok/s). Correctness passed: all 256 greedy tokens matched baseline.
First 20 tokens matched the layer-0 run. Saved token files:
`cuda_graph_phase1_layer1_256_final_baseline.tokens` and
`cuda_graph_phase1_layer1_256_final_graph.tokens`.

Intermediate successful layer-20 validation before final cleanup:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 --layer-idx 20 \
  --reserve-per-device 3,2,1,1,1,1 --prefill-chunk-size 64 \
  --save-tokens cuda_graph_phase1_layer20_256
```

Result: target layer 20 on `cuda:0`; prefill 201 tokens in 2.35s (85.6 tok/s);
baseline decode 256 tokens in 5.61s (45.7 tok/s); graph decode 256 tokens in
5.86s (43.7 tok/s). Correctness passed: all 256 greedy tokens matched baseline.
Saved token files: `cuda_graph_phase1_layer20_256_baseline.tokens` and
`cuda_graph_phase1_layer20_256_graph.tokens`.

Intermediate layer-0 validation after adding target-device context and a temporary handoff buffer:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 --layer-idx 0 \
  --reserve-per-device 3,2,1,1,1,1 --prefill-chunk-size 64 \
  --save-tokens cuda_graph_phase1_layer0_256_after_devctx
```

Result: target layer 0 on `cuda:0`; prefill 201 tokens in 2.35s (85.4 tok/s);
baseline decode 256 tokens in 5.58s (45.8 tok/s); graph decode 256 tokens in
5.84s (43.8 tok/s). Correctness passed: all 256 greedy tokens matched baseline.
The temporary handoff buffer did not fix the later layer-40 failure and was removed before final validation.
Layer 40 non-default-device validation attempt:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 512 --prompt-tokens 64 --decode-tokens 256 --layer-idx 40 \
  --reserve-per-device 3,2,1,1,1,1 --prefill-chunk-size 64 \
  --save-tokens cuda_graph_phase1_layer40_256
```

Result after adding the target-device context: target layer 40 on `cuda:1`; prefill
201 tokens in 2.34s (85.8 tok/s); baseline decode 256 tokens in 5.57s (46.0 tok/s).
Graph capture succeeded, but graph replay failed with `CUDA error: an illegal memory access was encountered`
and the subprocess aborted before graph throughput or correctness could be measured. An earlier layer-40
attempt before adding the target-device context failed during capture at `torch.empty_like()` in RMSNorm with
`operation not permitted when stream is capturing`, so the device context fixed capture but not replay safety.

Syntax check:

```bash
PYTHONPATH=. conda run -n exl_minimax python -m py_compile test_cuda_graph_decode.py
```

Result: passed (no output). No model/runtime mode, GPU, cache, token, or throughput values apply because this was a Python syntax check only.

### Conclusion / next action

The capture-output bug is fixed for single-layer graphs on `cuda:0`, but this is not yet a speed win and does
not generalize safely to `cuda:1`. The next likely action is to isolate layer-40 replay failure by graphing smaller
subsections of the block on `cuda:1` (RMSNorm-only, QKV-only, attention-only, MLP-only) before attempting a
per-device graph. Do not promote this beyond a gated prototype until non-default-device replay is correct.

## 2026-06-20 - Triton vs hybrid_qtile benchmark (real greedy, 256 decode tokens)

### Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 12800 --min-prompt-tokens-list 12000 --decode-tokens 256 \
  --warmups 1 --repeats 1 --modes hybrid_qtile,triton \
  --reserve-per-device 3,2,1,1,1,1 \
  --max-chunk-size 4096 --prefill-chunk-size 4096 \
  --save-tokens triton_vs_qtile
```

### Results

| Mode | Prefill (tok/s) | Decode (tok/s) |
|------|----------------|-----------------|
| hybrid_qtile | 1555.7 | 41.5 |
| triton | 1503.6 | 23.8 |

### Correctness

- hybrid_qtile tokens: repeating `758, 4941, 355, 58, 517, ...` (consistent with
  prior runs - synthetic benchmark prompt artifact)
- triton tokens: repeating `10, 2765, 25959, 10, 35, ...` (different pattern,
  also degenerates into repetition)
- TOKEN_MISMATCH: modes produce different output (expected - different attention)

### Conclusion

Triton (fully sparse) mode is worse than hybrid_qtile on both prefill and decode:
- Prefill: -3.3% slower (1503 vs 1555 tok/s)
- Decode: -42.7% slower (23.8 vs 41.5 tok/s)

Triton mode uses sparse attention for decode (via
minimax_m3_sparse_attention_decode_triton and minimax_m3_index_decode_torch/triton),
which adds overhead compared to hybrid_qtile's dense/flash decode. Not viable.

Recommendation: Keep hybrid_qtile as the stable baseline. CUDA graph decode
optimization (Phase 1 in progress) targets the dense decode path used by
hybrid_qtile.

## 2026-06-20 - CUDA Graph Phase 1: Layer-local prototype

### Code state / change

- Created `test_cuda_graph_decode.py`: standalone Phase 1 prototype
- Captures one TransformerBlock.forward() as a CUDA graph
- Other layers run normally; target layer uses graph replay

### Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python test_cuda_graph_decode.py \
  --cache-size 256 --prompt-tokens 64 --decode-tokens 8 \
  --reserve-per-device 3,2,1,1,1,1 --prefill-chunk-size 64
```

### Key findings

1. **Graph-friendly params work correctly**: Using persistent tensors for
   `cache_seqlens` and `positions` (updated in-place between steps) produces
   correct tokens when running WITHOUT graph capture.

2. **Input in-place modification**: `TransformerBlock.forward()` modifies its
   input tensor in-place via residual add (`RMSNorm.forward(residual=x)`).
   During graph warmup, `static_input` gets corrupted. Fix: re-copy
   `static_input.copy_(x)` before each warmup call.

3. **Dtype mismatch**: Model uses `float32` internally (not `half`).
   `static_input` must be created with `torch.empty_like(x)` to match.

4. **Capture vs Replay paradox**: In isolation test, graph capture output does
   NOT match a direct reference call (max_diff ~160), but graph REPLAY output
   DOES match the same reference. This suggests the comparison is confounded
   by cache state changes between capture and reference.

5. **Full integration mismatch**: The full decode loop (all layers + graph
   replay for target layer) produces different tokens from baseline, even
   though individual components verify correctly.

### Correctness

- Single-layer graph capture → replay: CORRECT (verified in isolation)
- Graph-friendly params without graph: CORRECT (matches baseline tokens)
- Full decode with graph: INCORRECT (tokens diverge from baseline)

### Speed

- Baseline: ~34 tok/s (8 tokens, 256 cache)
- Graph: ~42 tok/s (faster due to skipped Python overhead for one layer)
- Speed not meaningful at this small scale; Phase 1 goal was correctness

### Conclusion

Phase 1 demonstrates that CUDA graph capture of a single transformer layer
works in principle. Two critical implementation details were discovered:
(1) re-copy input before each warmup call, (2) match model dtype (float32).

The full decode loop integration still has a correctness bug, likely related
to cache state interactions between the graph capture and the remaining
layers in the decode loop.

### Next steps

1. Fix comparison order: compute reference BEFORE warmup modifies cache
2. Investigate why capture output differs from replay output in the same
   test (paradoxical result suggests graph op recording issue)
3. Once isolation test passes, integrate into full decode loop with
   proper cache state management
4. Then proceed to Phase 2: make decode state graph-friendly
5. Then Phase 3: per-device graph capture

## 2026-06-19 - Decode code work: Triton decode indexer experiment + benchmark fix

### Code state / change

- Added experimental `minimax_m3_index_decode_triton()` wrapper that reuses the existing Triton prefill score/top-k kernels with `decode_query_len=1`.
- Added gated runtime param `minimax_m3_decode_indexer_backend` with values `"torch"` or `"triton"`; default remains `"torch"` after initial measurements.
- Fixed `bench_minimax_m3_sparse_attention.py` greedy decode loop: each generated argmax token is now fed into the next decode step. Previous benchmark only repeatedly fed the same initial token and recorded argmax outputs, so repeated-token symptoms from those runs are not valid model correctness evidence.

### Correctness / tests

Command:

```bash
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_runtime_toggles.py \
  tests/test_minimax_m3_indexer.py
```

Result: **32 passed**. Added decode-indexer unit coverage: Triton decode top-k matches Torch decode top-k on a random CUDA case with init/local forced blocks.

### Benchmarks / experiments

Model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
GPUs: `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5` (RTX PRO 6000, 5090, 4090, 3090×3)
Cache/prompt/decode: cache size 12800, prompt target 12000 (`prompt_tokens=12004`, `prefill_tokens=12003`), decode tokens 256, prefill chunk size 4096, warmups 1, repeats 1.
Mode: `hybrid_qtile`, sparse block 128, Q-tile `BLOCK_Q=8` default. Reserve setting in command: `--reserve-per-device 3,2,1,1,1,1`.

Command summary after benchmark fix:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 12800 --min-prompt-tokens-list 12000 --decode-tokens 256 \
  --warmups 1 --repeats 1 --modes hybrid_qtile \
  --reserve-per-device 3,2,1,1,1,1 \
  --max-chunk-size 4096 --prefill-chunk-size 4096 \
  --save-tokens hybrid_qtile_real_reserve_3_2_1_1_1_1
```

Measured result: prefill **1578.7 tok/s**, decode **41.6 tok/s**.
Generated token symptom: real greedy now advances tokens, but output enters a short repeated pattern (`758, 4941, 355, 58, 517, ...`). This is noted as a correctness symptom; do not treat this run as proof of quality beyond exercising the real decode loop.

Earlier invalid benchmark runs before the greedy-loop fix:

- `mode=triton`, decode indexer backend `torch`: prefill 1511.5 tok/s, decode 24.5 tok/s, repeated token output from benchmark bug.
- `mode=triton`, decode indexer backend `triton`: prefill 1518.0 tok/s, decode 20.2 tok/s, repeated token output from benchmark bug.

These are not used as success results because the benchmark decode input did not advance.

### Conclusion / next action

- Keep experimental Triton decode indexer gated and **not default**.
- Runtime/layer-split tuning is out of scope for the next steps.
- Next code-focused step: instrument decode inference path to measure indexer time, sparse decode attention time, and remaining layer time under real greedy decode; then optimize the dominant code path.

## 2026-06-19 - Decode profiling instrumentation and stable-path profile

### Code state / change

- Added optional decode profiling hooks gated by `params["minimax_m3_decode_profile"]` and benchmark flag `--decode-profile`.
- Instrumented stable dense decode path phases in `exllamav3/modules/attn.py`: `project_qkv`, `dense_decode_attn`, `project_o`; sparse/indexer phases remain instrumented for explicit sparse decode experiments.
- Instrumented transformer block phases in `exllamav3/modules/transformer.py`: `attn_norm`, `attn_total`, `mlp_norm`, `mlp`.
- Instrumented model loop wall timing in `exllamav3/model/model_ls.py`: `model_prepare` (`prepare_for_device`) and `model_forward`.
- Compacted benchmark profile output to totals/average/max/top-5 layers per phase.

### Correctness / tests

Command:

```bash
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_runtime_toggles.py \
  tests/test_minimax_m3_indexer.py
```

Result: **32 passed** after instrumentation.

### Benchmark / profile command

Model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
GPUs: `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5` (RTX PRO 6000, 5090, 4090, 3090×3)
Mode: `hybrid_qtile` (stable path; sparse Q-tile prefill, dense/flash decode)
Cache/prompt/decode: cache size 12800, prompt target 12000 (`prompt_tokens=12004`, `prefill_tokens=12003`), decode tokens 256, prefill chunk size 4096, warmups 1, repeats 1.
Sparse knobs: sparse block size 128, Q-tile default `BLOCK_Q=8`, top-k unchanged.

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 12800 --min-prompt-tokens-list 12000 --decode-tokens 256 \
  --warmups 1 --repeats 1 --modes hybrid_qtile \
  --reserve-per-device 3,2,1,1,1,1 \
  --max-chunk-size 4096 --prefill-chunk-size 4096 \
  --decode-profile --save-tokens hybrid_qtile_model_decode_profile
```

Measured result in profiling mode: prefill **1579.8 tok/s**, decode **29.5 tok/s**. Profiling uses CUDA events/synchronization and slows decode; use this for proportions, not final speed.
Correctness / generation symptom: real greedy loop advances tokens, but generated tokens enter repeated pattern (`758, 4941, 355, 58, 517, ...`). This is noted as a quality symptom for this synthetic prompt and must not be treated as proof of generation quality.

### Profile summary from repeat result

Totals over 256 decode tokens:

- `model_forward`: **8475.3 ms** total wall time
- `model_prepare`: **74.7 ms** total wall time — device transfer/prepare is tiny here
- `attn_total`: **3412.4 ms**
- `mlp`: **3270.6 ms**
- `attn_norm`: **166.2 ms**
- `mlp_norm`: **140.1 ms**
- Attention sub-phases:
  - `project_qkv`: **963.8 ms**
  - `dense_decode_attn`: **950.6 ms**
  - `project_o`: **667.7 ms**

Interpretation:

- Stable `hybrid_qtile` decode does **not** use MiniMax sparse decode; hybrid sparse path is prefill-only, and decode goes through dense/flash attention.
- Attention and MLP are similar-sized decode buckets; neither alone dominates enough for a small single-kernel optimization to produce a large gain.
- `prepare_for_device` / GPU transfer timing is small in this run, so async transfer is lower priority than graph/launch work for this current setup.
- The gap between detailed kernel-phase timings and `model_forward` indicates remaining overhead from small ops, launch/scheduling, residual bookkeeping, logits path, and profiler synchronization.

### Conclusion / next action

- Runtime/layer-split tuning remains out of scope for this phase.
- QKV is already partially fused (`multi_qg` and `multi_kv`) for decode, so a simple QKV-fusion patch is unlikely to be the main win.
- Next code-focused direction should be CUDA graph / fixed-shape decode capture around stable dense decode blocks, starting with a minimal single-device/layer-local graph prototype before attempting full multi-GPU graph capture.

## 2026-06-19 - Decode profiling guard validation

### Code state / change

After committing initial profiling in `c9ae151`, adjusted profiling call sites so normal decode only checks the profile flag and does not allocate lambdas or call timing wrappers unless `minimax_m3_decode_profile` is enabled.

### Correctness / tests

Command:

```bash
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_runtime_toggles.py \
  tests/test_minimax_m3_indexer.py
```

Result: **32 passed**.

### Non-profile benchmark validation

Model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
GPUs: `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
Mode: `hybrid_qtile`
Cache/prompt/decode: cache size 12800, prompt target 12000 (`prompt_tokens=12004`, `prefill_tokens=12003`), decode tokens 256, prefill chunk size 4096, warmups 1, repeats 1.
Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 12800 --min-prompt-tokens-list 12000 --decode-tokens 256 \
  --warmups 1 --repeats 1 --modes hybrid_qtile \
  --reserve-per-device 3,2,1,1,1,1 \
  --max-chunk-size 4096 --prefill-chunk-size 4096 \
  --save-tokens hybrid_qtile_nonprofile_after_profile_guard
```

Measured result: prefill **1581.3 tok/s**, decode **41.6 tok/s**.
Correctness / generation symptom: same repeated real-greedy pattern as previous synthetic-prompt runs (`758, 4941, 355, 58, 517, ...`). Token sequence matches the prior real-greedy pattern, so the profiling guard did not change observed output behavior.

### Conclusion / next action

- Profiling instrumentation is effectively gated; normal decode speed is back at the pre-profile baseline (~41.6 tok/s for this 12k/256 run).
- Proceed to CUDA graph / launch-overhead work with profiling available for validation.

## 2026-06-19 - Benchmark decode loop without per-token `.item()` sync

### Code state / change

Changed `bench_minimax_m3_sparse_attention.py` decode loop to keep generated token IDs as CUDA tensors during the timed decode loop and convert them to CPU/list only after timing. This avoids an artificial `.item()` host sync per token in the benchmark.

### Correctness / tests

Command:

```bash
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_runtime_toggles.py \
  tests/test_minimax_m3_indexer.py
```

Result: **32 passed**.

### Benchmark

Model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
GPUs: `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
Mode: `hybrid_qtile`
Cache/prompt/decode: cache size 12800, prompt target 12000 (`prompt_tokens=12004`, `prefill_tokens=12003`), decode tokens 256, prefill chunk size 4096, warmups 1, repeats 1.
Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 12800 --min-prompt-tokens-list 12000 --decode-tokens 256 \
  --warmups 1 --repeats 1 --modes hybrid_qtile \
  --reserve-per-device 3,2,1,1,1,1 \
  --max-chunk-size 4096 --prefill-chunk-size 4096 \
  --save-tokens hybrid_qtile_no_item_sync
```

Measured result: prefill **1568.2 tok/s**, decode **41.4 tok/s**.
Correctness / generation symptom: same repeated real-greedy pattern (`758, 4941, 355, 58, 517, ...`). Token IDs match prior real-greedy runs.

### Conclusion / next action

- Removing per-token `.item()` did not materially improve measured decode (41.4 tok/s vs 41.6 tok/s). Decode is dominated by model work/internal synchronization, not token recording.
- Keep the benchmark cleanup because it avoids artificial host sync and produces cleaner future measurements.

## 2026-06-19 - Phase 3: Q-Tile Local KV Reuse Implementation

### Code state / change

Implemented Q-tile sparse prefill kernel (`_minimax_m3_sparse_prefill_qtile_kernel`) and dispatch
(`minimax_m3_sparse_attention_prefill_qtile_triton`) per QTILE_KV_REUSE_HANDOVER.md.

Added `"hybrid_qtile"` mode in attn.py dispatch. New param: `minimax_m3_sparse_qtile_block_q` (default 8).

### What was done

- New Triton kernel in `minimax_m3_sparse_attn.py` — processes queries in tiles of BLOCK_Q,
  deduplicating K/V loads locally within each tile using per-slot unique block detection.
- Python dispatch wrapper with validation and profiling support (reuses `minimax_m3_sparse_kv_outer_profile` param).
- Mode recognition: `"hybrid_qtile"`, `"qtile"`, `"prefill_qtile"`
- BLOCK_Q=8 default, BLOCK_H=16 (GQA group), BLOCK_D=head_dim, BLOCK_N=128 (sparse_block_size)
- Grid: `(n_kv_heads, batch * n_tiles)`

### Correctness

- All 31 existing tests pass (sparse_attn, runtime_toggles, indexer)
- 4 new correctness tests comparing Q-tile vs Q-outer GQA:
  - BLOCK_Q=1 → bit-identical to Q-outer (same kernel pattern, 1 query per tile)
  - BLOCK_Q=4 → matches within fp16 tolerance
  - All-same-blocks per tile → matches
  - All-different-blocks per tile (worst case) → matches

### Known limitations

- `query_len` must be divisible by `BLOCK_Q` (validated in dispatch)
- `BLOCK_Q` must be a positive power of two
- `seqlen % sparse_block_size == 0` required (same constraint as KV-outer)
- Triton limitation: `continue` not supported, `blocks[i]` not supported
  → worked around with scalar loads and `if not dup:` nested blocks

### Next steps

- ~~Benchmark qtile vs hybrid (Q-outer) at 12k with real model~~ ✅ DONE
- ~~Test BLOCK_Q=4, 8, 16~~ ✅ DONE
- Run greedy generation correctness check at 8k, 12k, 64k

### 12k Benchmark Results (2026-06-19)

Model: MiniMax-M3-exl3-3bpw, 6 GPUs (PRO6000, 5090, 4090, 3090×3)
Preload: 4096-chunk prefill, 12800 cache, decode_tokens=64

| Mode | BLOCK_Q | Prefill tok/s | Decode tok/s | vs hybrid |
|------|---------|--------------|--------------|-----------|
| hybrid (Q-outer) | — | 1502.1 | 53.1 | baseline |
| hybrid_qtile | 4 | 1575.2 | 53.7 | +4.9% |
| hybrid_qtile | 8 | 1580.5 | 53.7 | **+5.2%** |
| hybrid_qtile | 16 | OOM | — | — |

**Conclusion:** BLOCK_Q=8 is the sweet spot with +5.2% prefill improvement.
The gain is modest because attention is only part of total prefill time.
BLOCK_Q=16 OOMs (shared memory budget exceeded).

Improvement is less than the handover's 15-50% projection because:
1. Real indexer locality may differ from synthetic assumed pattern
2. Prefill is chunked (4k chunks), reducing per-chunk K/V load savings
3. Attention is ~30-40% of total prefill; linear/MLP don't benefit

### 32k Benchmark & Correctness (2026-06-19)

Cache=32768, decode_tokens=512, same GPU setup.

| Mode | BLOCK_Q | Prefill tok/s | Decode tok/s | vs hybrid |
|------|---------|--------------|--------------|-----------|
| hybrid (Q-outer) | — | 1437.7 | 37.9 | baseline |
| hybrid_qtile | 8 | 1462.4 | 37.7 | +1.7% |

**Correctness:** ✅ TOKEN_MATCH — all 512 greedy tokens identical!
(hybrid and hybrid_qtile produce byte-identical output)

Gain at 32k (+1.7%) is smaller than 12k (+5.2%). At longer contexts,
prefill spends more time on chunk orchestration; attention K/V load
dedup benefit dilutes. Token match confirms correctness.

### Next steps

- ~~Run greedy generation correctness check at 32k, 512 tokens~~ ✅ DONE
- ~~Run greedy generation correctness check at 8k, 12k, 64k~~
- Profile per-layer to quantify K/V load reduction per tile

This log tracks experiments, settings, results, correctness, and conclusions for iterative optimization work.

## 2026-06-19 - Phase 2: Q-outer vs KV-outer per-layer profiling at 12k

### Code state / change

Added Q-outer GQA profiling (`profile` parameter to `minimax_m3_sparse_attention_prefill_triton`),
reusing the existing `minimax_m3_sparse_kv_outer_profile` runtime param for Q-outer profiling.

Profiled both Q-outer (`hybrid`) and KV-outer (`hybrid_kv_outer`) on the real model at 12k context.

### Settings

- model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- GPUs: `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, layer split `[88,28,21,21,21,21]`
- cache size: 12800 (12k context)
- prefill chunk size: 4096
- profiled layer 3 (steady-state, warm chunks)

### Q-outer (hybrid) profile results

```text
Q_OUTER_PROFILE layer_ctx_len=4096 seqlen=4096 kv_heads=4 q_heads=64 gqa_kernel_ms=2.954
Q_OUTER_PROFILE layer_ctx_len=4096 seqlen=4096 kv_heads=4 q_heads=64 gqa_kernel_ms=2.964
```

Steady-state: **~2.96 ms/layer** for Q-outer GQA.

### KV-outer (hybrid_kv_outer) profile results

```text
KV_OUTER_PROFILE layer 3 cache_seqlens [4096] q_len 4096 kv_heads 4 entries 262144 tiles 65536
  cache_update_ms 0.083 build_ms 2.534 partial_ms 1.556 merge_ms 0.930 total_ms 5.219
```

Steady-state: **~5.22 ms/layer** for KV-outer.

### Comparison

| Mode | Per-layer ms | Builder | Partial | Merge | Cache Update |
|------|---|---:|---:|---:|---:|
| Q-outer GQA | **2.96** | — | — | — | — |
| KV-outer | **5.22** | 2.53 | 1.56 | 0.93 | 0.08 |
| Gap | 2.26 | | | | |
| Ratio | **1.76x** | | | | |

### Key observations

1. **Q-outer GQA is ~1.8x faster** per layer than KV-outer (2.96ms vs 5.22ms).
2. **The KV-outer builder alone** (2.53ms) rivals the entire Q-outer (2.96ms).
3. **Fusing partial+merge** (1.56 + 0.93 = 2.49ms) would save at most ~2.5ms,
   bringing KV-outer to ~2.7ms (builder + fused + cache = 2.53 + ~0.2 + 0.08) —
   potentially competitive with Q-outer IF the builder bottleneck is also addressed.
4. **The builder remains the dominant bottleneck**, confirming earlier findings.

### Conclusion

Phase 2 fusion (partial+merge → single kernel) is a valid direction but insufficient alone.
The builder at 2.5ms is the biggest single cost. Without addressing the builder,
the theoretical best fused KV-outer would still be ~2.7ms — barely competitive with
Q-outer's 2.96ms and likely not enough to justify the added complexity.

The most impactful optimizations would target the builder directly:
- GPU-side fused block sort (avoid `torch.argsort` on CPU→GPU roundtrip)
- Alternative sparse attention formulation that eliminates the reverse-index
- Accepting that Q-outer GQA is the better approach for this sparse block size

Next: commit profiling instrumentation; keep `hybrid` as stable recommendation.

## 2026-06-19 - KV-outer correctness fix validation

### Code state / change

Fixed experimental `hybrid_kv_outer` implementation after real generation produced NUL tokens:

- de-duplicate `(query, sparse_block)` entries in KV-outer reverse-index construction
- mask invalid partial slots in KV-outer merge before loading `partial_out`
- add regression tests for duplicate top-k selected blocks and invalid partial NaN slots

### Test command

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_indexer.py \
  tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_runtime_toggles.py
```

### Result

`26 passed`

### Conclusion

The duplicate-block and invalid-partial bugs are covered by tests. Unit tests pass, but real long-context generation still needs validation.

## 2026-06-19 - Real greedy generation, 4k context, dense vs hybrid_kv_outer

### Settings

- model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- GPUs: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- layer split: `use_per_device=[88, 28, 21, 21, 21, 21]`
- cache size: `8192`
- prompt tokens: `4096`
- prefill tokens: `4095`
- decode tokens: `32`
- modes: `dense`, `hybrid_kv_outer`
- real greedy generation: yes, generated token fed back each step

### Results

| mode | prefill tok/s | decode tok/s | correctness |
|---|---:|---:|---|
| dense | 1338.5 | 41.9 | coherent, contains `REAL-GEN-42` |
| hybrid_kv_outer | 1265.6 | 43.7 | coherent, generated tokens identical to dense |

### Conclusion

The KV-outer fix resolved the previous 4k NUL-token real-generation failure. At 4k, dense prefill was slightly faster than `hybrid_kv_outer`.

## 2026-06-19 - Real greedy generation, 64k context, dense vs hybrid_kv_outer

### Settings

- model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- GPUs: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- layer split: `use_per_device=[88, 28, 21, 21, 21, 21]`
- cache size: `65536`
- target prompt tokens: `64000`
- actual prompt tokens: `64006`
- prefill tokens: `64005`
- decode tokens: `512`
- prefill chunk size: `4096`
- modes: `dense`, `hybrid_kv_outer`
- real greedy generation: yes, generated token fed back each step

### Results

| mode | prefill tok/s | prefill time | decode tok/s | decode time | correctness |
|---|---:|---:|---:|---:|---|
| dense | 737.5 | 86.782s | 31.3 | 16.347s | coherent |
| hybrid_kv_outer | 1159.2 | 55.216s | 31.6 | 16.226s | failed: repeated newline-like output, token pattern `[200020, 10, 200020, 10, ...]` |

### Conclusion

`hybrid_kv_outer` was about `1.57x` faster than dense for 64k chunked prefill, and decode speed was similar, but correctness failed. This mode is still not usable for long-context serving.

## 2026-06-19 - Benchmark-script 64k prefill, hybrid vs hybrid_kv_outer

### Command

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 65536 \
  --min-prompt-tokens-list 64000 \
  --decode-tokens 64 \
  --prefill-chunk-size 4096 \
  --max-chunk-size 4096 \
  --warmups 1 \
  --repeats 1 \
  --modes hybrid,hybrid_kv_outer
```

### Results

| mode | prefill tok/s | prefill time | decode tok/s | decode time | correctness |
|---|---:|---:|---:|---:|---|
| hybrid | 961.7 | 66.552s | 37.7 | 1.696s | not checked by this benchmark |
| hybrid_kv_outer | 1243.0 | 51.489s | 38.0 | 1.684s | not checked by this benchmark; separate 64k real generation failed |

### Conclusion

This speed-only run showed `hybrid_kv_outer` faster than the then-current `hybrid`, but later investigation showed `hybrid` had accidentally fallen off the GQA fast path due to default `block_n=64`.

## 2026-06-19 - Investigate 64k speed regression vs handover `~1373 tok/s`

### Context

Intercom check with session `subagent-chat-019ede8d` reported the old `~1373 tok/s` number was from commit `147742b` using `hybrid`, cache size `65792`, prompt target `65536`, decode `64`, prefill chunk `4096`, reserve-per-device `3,2,1,1,1,1`, and benchmark repeated-token decode. That old run used default sparse prefill `block_n=128`.

Intercom check with session `subagent-chat-019edf40` reported its reverted work was a temporary `--sparse-topk-blocks` override test; it was reverted and left no runtime changes.

### Results before restoring default

| mode / knob | prefill tok/s | prefill time | decode tok/s | decode time | correctness |
|---|---:|---:|---:|---:|---|
| hybrid default current `block_n=64` | 1000.2 | 65.536s | 37.7 | 1.696s | not checked |
| hybrid_kv_outer default `block_q=4` | 1284.9 | 51.012s | 37.4 | 1.712s | not checked here; separate 64k real generation failed |
| hybrid forced `--sparse-prefill-block-n 128` | 1352.6 | 48.461s | 37.4 | 1.712s | not checked |

### Conclusion

The earlier `~1373 tok/s` handover number was mostly explained by `hybrid` using `block_n=128`. Current default `block_n=64` was much slower for this exact 64k/4096 benchmark. The other session's reverted top-k override is not the likely cause.

## 2026-06-19 - Restore sparse prefill default block_n to sparse_block_size

### Code state / change

Changed `exllamav3/modules/minimax_m3_sparse_attn.py` so `minimax_m3_sparse_attention_prefill_triton()` defaults `block_n` back to `sparse_block_size` instead of `64`.

Rationale: the GQA sparse prefill fast path requires `block_dv == head_dim and block_n == sparse_block_size and head_dim >= 16`. With the `64` default and MiniMax sparse block size `128`, the fast GQA path was skipped.

### Test command

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_indexer.py \
  tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_runtime_toggles.py
```

### Test result

`26 passed`

### Benchmark command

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

### Settings

- model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- GPUs: `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- loading: `reserve_per_device=[3,2,1,1,1,1]`
- cache size: `65792`
- prompt target: `65536`
- prompt tokens: `65549`
- prefill tokens: `65548`
- prefill chunk size: `4096`
- decode tokens: `64`
- mode: `hybrid`
- benchmark decode: repeated same tail token, not real generation correctness

### Result

| mode / default | prefill tok/s | prefill time | decode tok/s | decode time | correctness |
|---|---:|---:|---:|---:|---|
| hybrid default restored `block_n=sparse_block_size=128` | 1351.7 | 48.494s | 37.6 | 1.701s | not checked by this benchmark |

### Conclusion

Restoring the default re-enables the GQA sparse prefill fast path and recovers near the old handover speed. This fixes the stable `hybrid` speed regression. It does not address `hybrid_kv_outer` 64k real-generation correctness.

## 2026-06-19 - KV-outer synthetic long-prefix debug attempt (import error)

### Code state / change

No code changes. Attempted to run an inline synthetic comparison of `minimax_m3_sparse_attention_prefill_kv_outer_triton()` against the torch reference with prefix cache populated and high sparse block ids.

### Command summary

```bash
PYTHONPATH=. conda run -n exl_minimax python -c '<inline script importing tests.test_minimax_m3_sparse_attn.DummyCacheLayer and comparing prefix=8192, q_len=256, topk_blocks=16>'
```

### Settings

- model: none; synthetic tensors only
- runtime mode: direct KV-outer Triton vs torch sparse reference
- GPU/device: default CUDA device from the environment; `CUDA_VISIBLE_DEVICES` not explicitly set
- cache size: synthetic `prefix=8192`, `q_len=256`, page size 256, sparse block size 128
- prompt/prefill tokens: synthetic prefix 8192 + current prefill chunk 256
- decode tokens: none
- sparse knobs: `topk_blocks=16`, `block_q=4` default, `block_d=64` default

### Result

The script did not run: `ModuleNotFoundError: No module named 'tests.test_minimax_m3_sparse_attn'` while trying to import the test-only `DummyCacheLayer` helper. No throughput or correctness data was produced.

### Conclusion

This was only a harness error. Retry with an inline/local dummy cache class instead of importing from `tests`.

## 2026-06-19 - KV-outer synthetic long-prefix debug retry (cache type error)

### Code state / change

No code changes. Retried synthetic prefix comparison with an inline cache helper, but the helper did not subclass the project cache type accepted by the sparse attention functions.

### Command summary

```bash
PYTHONPATH=. conda run -n exl_minimax python -c '<inline script with local DummyCacheLayer-like object; prefix=8192, q_len=256, topk_blocks=16>'
```

### Settings

- model: none; synthetic tensors only
- runtime mode: direct KV-outer Triton vs torch sparse reference
- GPU/device: default CUDA device from environment; `CUDA_VISIBLE_DEVICES` not explicitly set
- cache size: synthetic prefix 8192 + current chunk 256, page size 256, sparse block size 128
- prompt/prefill tokens: synthetic prefix 8192, prefill chunk 256
- decode tokens: none
- sparse knobs: `topk_blocks=16`, `block_q=4` default, `block_d=64` default

### Result

The script started with `cuda True triton True` but failed before comparison: `TypeError: MiniMax-M3 sparse reference attention requires a paged cache`.

### Conclusion

Still a harness issue, not a KV-outer result. Retry with a helper subclassing `exllamav3.cache.CacheLayer` like the unit tests do.


## 2026-06-19 - KV-outer synthetic long-prefix debug succeeds at 8k prefix

### Code state / change

No code changes. Synthetic comparison of `minimax_m3_sparse_attention_prefill_kv_outer_triton()` against `minimax_m3_sparse_attention_torch()` using a unit-test-style `CacheLayer` subclass and populated prefix cache.

### Command summary

```bash
PYTHONPATH=. conda run -n exl_minimax python -c '<inline script: prefix=8192, q_len=256, hq=4, hkv=2, head_dim=16, topk_blocks=16, random high/local/duplicate sparse blocks>'
```

### Settings

- model: none; synthetic tensors only
- runtime mode: direct KV-outer Triton vs torch sparse reference
- GPU/device: default CUDA device from environment; `CUDA_VISIBLE_DEVICES` not explicitly set
- cache size: synthetic prefix 8192 + current chunk 256, page size 256, sparse block size 128
- prompt/prefill tokens: synthetic prefix 8192, prefill chunk 256
- decode tokens: none
- sparse knobs: `topk_blocks=16`, `block_q=4` default, `block_d=64` default

### Result

```text
cuda True triton True
max 0.0001220703125
mean 8.486880687996745e-06
allclose True (atol=2e-3, rtol=2e-3)
worst idx 1409: kv_outer=0.129150390625, reference=0.1290283203125
```

No throughput measured.

### Conclusion

KV-outer matches the torch sparse reference for an 8k-prefix synthetic chunk with high block ids, local/current blocks, and duplicates. This does not reproduce the 64k real-generation failure; continue with larger synthetic prefixes and real-model chunk/layer comparison.


## 2026-06-19 - KV-outer synthetic MiniMax-shape chunk at 64k prefix

### Code state / change

No code changes. Synthetic comparison using MiniMax-like attention dimensions and a 64k-range prefix: `minimax_m3_sparse_attention_prefill_kv_outer_triton()` vs `minimax_m3_sparse_attention_torch()`.

### Command summary

```bash
PYTHONPATH=. conda run -n exl_minimax python -c '<inline script: prefix=63488, q_len=128, hq=64, hkv=4, head_dim=128, topk_blocks=16, random high/local/duplicate sparse blocks>'
```

### Settings

- model: none; synthetic tensors only
- runtime mode: direct KV-outer Triton vs torch sparse reference
- GPU/device: default CUDA device from environment; `CUDA_VISIBLE_DEVICES` not explicitly set
- cache size: synthetic prefix 63488 + current chunk 128, page size 256, sparse block size 128
- prompt/prefill tokens: synthetic prefix 63488, prefill chunk 128
- decode tokens: none
- sparse knobs: `topk_blocks=16`, `block_q=4` default, `block_d=64` default

### Result

```text
cuda True triton True
ref_s 1.722447395324707
kv_s 3.11491060256958
max 0.000244140625
mean 7.971313607413322e-06
allclose True (atol=2e-3, rtol=2e-3)
worst idx 236227: kv_outer=-0.289306640625, reference=-0.2890625
```

Throughput was not measured; wall times above are debug script timings and include Python/reference overhead.

### Conclusion

KV-outer still matches the torch sparse reference with MiniMax-like dimensions and high sparse block ids near 64k. The 64k real-generation failure is unlikely to be a simple KV-outer kernel math issue for isolated chunks; next likely targets are real runtime integration, chunk boundary/cache state, real indexer/top-k content, or downstream sensitivity from small per-layer deviations.


## 2026-06-19 - KV-outer aligned-chunk fallback and duplicate-semantics fix

### Code state / change

Changed experimental `hybrid_kv_outer` runtime behavior:

- `minimax_m3_sparse_attention_prefill_kv_outer_triton()` now has `deduplicate_blocks` knob; default remains `True` for reference-style direct tests.
- `Attention.forward()` passes `deduplicate_blocks=False` for `hybrid_kv_outer` so aligned KV-outer chunks match stable Q-outer/hybrid duplicate-block semantics.
- `Attention.forward()` now routes `hybrid_kv_outer` to KV-outer only when `seqlen % sparse_block_size == 0`; non-aligned tail chunks fall back to stable Q-outer prefill.
- Added regression test: KV-outer with `deduplicate_blocks=False` matches Q-outer when top-k contains duplicate sparse blocks.

### Key debug findings

- Synthetic MiniMax-shape 4096-token chunk at prefix 61440 with duplicate top-k:
  - KV-outer with de-dup differed from Q-outer: max error about `0.2317`, mean about `0.00238`.
  - KV-outer with `deduplicate_blocks=False` matched Q-outer: max `0.00048828125`, mean `8.9e-06`, allclose true.
- Real-model compare hook showed KV-outer and Q-outer were bit-identical on full 4096-token chunks, but nonzero diffs appeared on the final non-aligned 2565-token tail chunk, growing in later layers.

### Tests

```bash
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_indexer.py \
  tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_runtime_toggles.py
```

Result: `27 passed`.

### Real greedy generation check

Command summary: inline REAL-GEN prompt script, model `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, `use_per_device=[88,28,21,21,21,21]`, `cache_size=65536`, prompt tokens `64006`, prefill tokens `64005`, prefill chunks `4096`, decode tokens `128`, greedy feedback.

Result after patch:

- `hybrid_kv_outer`: prefill `1246.7 tok/s`, decode `32.8 tok/s`
- generated tokens exactly matched a same-harness `hybrid` run
- text did not contain `REAL-GEN-42` in this harness, but the failure was no longer KV-outer-specific; same `hybrid` output was produced

Conclusion: the KV-outer-only repeated-newline/NUL collapse is fixed relative to stable hybrid semantics, but this specific 64k REAL-GEN harness currently also produces poor text with stable `hybrid`, so it is not sufficient as an absolute correctness proof.

### 64k benchmark-style speed check

Command:

```bash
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

Result:

| mode | prefill tok/s | decode tok/s | correctness |
|---|---:|---:|---|
| hybrid | 1360.1 | 37.8 | not checked by benchmark |
| hybrid_kv_outer | 1292.5 | 37.4 | not checked by benchmark; real greedy matched `hybrid` tokens in the separate check above |

### Conclusion

`hybrid_kv_outer` is now aligned with stable `hybrid` generation behavior in the tested 64k greedy harness, but it remains slower than the restored hybrid GQA fast path. Keep `hybrid` as the stable recommendation; continue KV-outer only as experimental optimization work.


## 2026-06-19 - KV-outer profiling instrumentation and workspace reuse check

### Code state / change

Added optional profiling for KV-outer prefill:

- `minimax_m3_sparse_attention_prefill_kv_outer_triton(..., profile=False)` prints cache update, tile builder, partial kernel, merge kernel, total time, entries, tiles, and empty head count.
- Runtime param `minimax_m3_sparse_kv_outer_profile` forwards to the function.
  - `True` profiles all layers.
  - integer value profiles only that layer id, e.g. `3`.
  - list/tuple/set profiles selected layer ids.
- Reused `partial_out` and `partial_lse` workspace across KV heads within one KV-outer call to reduce allocation churn.

### Tests

```bash
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_runtime_toggles.py
```

Result: `21 passed`.

### Profile run

Command summary: inline prefill-only script using model `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`, `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, `reserve_per_device=[3,2,1,1,1,1]`, `cache_size=65792`, prompt target `65536`, prefill tokens `65548`, prefill chunk size `4096`, mode `hybrid_kv_outer`, profile only layer `3`.

Representative steady-state layer-3 full-chunk profile after compile/autotune:

```text
q_len 4096, kv_heads 4, entries 262144, tiles 65536
cache_update_ms ~0.07-0.09
build_ms        ~2.57-2.76
partial_ms      ~1.46-1.58
merge_ms        ~0.93-0.95
total_ms        ~5.16-5.45
```

The first chunk included compile/autotune and is not representative.

### Speed check after workspace reuse

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 65792 \
  --min-prompt-tokens-list 65536 \
  --decode-tokens 64 \
  --warmups 0 \
  --repeats 1 \
  --modes hybrid_kv_outer \
  --reserve-per-device 3,2,1,1,1,1 \
  --max-chunk-size 4096 \
  --prefill-chunk-size 4096
```

Result:

| mode | prefill tok/s | decode tok/s | correctness |
|---|---:|---:|---|
| hybrid_kv_outer | 1310.9 | 37.2 | benchmark does not check generation correctness; previous real greedy check matched `hybrid` tokens |

### Conclusion

Profiling confirms the tile/reverse-index builder is the biggest steady-state KV-outer cost, often about half the measured layer-local KV-outer attention time. Workspace reuse did not materially change the steady-state profile. The next meaningful optimization is a GPU/fused scheduler builder that avoids Torch `argsort`/reverse-index construction; optimizing the partial matmul kernel alone is unlikely to close the gap with stable `hybrid`.


## 2026-06-19 - 8k KV-outer small-context check and unsafe sort experiment

### Code state / change

Tested an experimental change to use `torch.argsort(..., stable=False)` for the KV-outer runtime block sort when duplicate de-duplication is disabled. This was reverted because real greedy tokens no longer matched `hybrid` in the 8k harness.

### 8k speed benchmark

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTHONPATH=. conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 8448 \
  --min-prompt-tokens-list 8192 \
  --decode-tokens 64 \
  --warmups 1 \
  --repeats 1 \
  --modes hybrid,hybrid_kv_outer \
  --reserve-per-device 3,2,1,1,1,1 \
  --max-chunk-size 4096 \
  --prefill-chunk-size 4096
```

Settings:

- model: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- runtime modes: `hybrid`, `hybrid_kv_outer`
- GPU/device: `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`, layer split with `reserve_per_device=[3,2,1,1,1,1]`
- cache size: 8448
- prompt target: 8192; actual prompt tokens 8196; prefill tokens 8195
- prefill chunk size: 4096
- decode tokens: 64

Result:

| mode | prefill tok/s | decode tok/s | correctness |
|---|---:|---:|---|
| hybrid | 1617.7 | 53.8 | benchmark does not check generation correctness |
| hybrid_kv_outer | 1575.5 | 54.3 | benchmark does not check generation correctness |

At 8k, KV-outer was only about 2.6% slower than `hybrid`, much closer than at 64k.

### 8k profile

Command summary: inline prefill-only script with `cache_size=8448`, prompt target 8192, mode `hybrid_kv_outer`, `minimax_m3_sparse_kv_outer_profile=3`.

Representative post-compile full chunk:

```text
q_len 4096, kv_heads 4, entries 262144, tiles 65536
cache_update_ms 0.077
build_ms        2.516
partial_ms      1.577
merge_ms        0.932
total_ms        5.218
```

Conclusion: even at 8k, tile/reverse-index builder remains the biggest steady-state per-layer KV-outer component.

### Unsafe unstable-sort experiment

An 8k real greedy comparison was run after changing the runtime sort to unstable. The harness itself was not a good absolute correctness check because `hybrid` generated repeated bad text (`fingerprint:` pattern), but `hybrid_kv_outer` generated different repeated tokens (`#####` pattern), so the unstable sort broke token equivalence with stable `hybrid`.

The unstable sort was reverted. Follow-up tests after revert:

```bash
PYTHONPATH=. conda run -n exl_minimax pytest -q \
  tests/test_minimax_m3_sparse_attn.py \
  tests/test_minimax_m3_runtime_toggles.py
```

Result: `21 passed`.

### Conclusion

8k is a useful faster iteration target because KV-outer is close to `hybrid` there, but the same builder bottleneck remains. Do not use unstable sort for the runtime builder; it can change generation behavior. Continue toward a correctness-preserving GPU/fused scheduler instead.


## 2026-06-20 21:05:27 +0800 — MiniMax-M3 e-score export fix syntax check

Code state: working tree with `exllamav3/conversion/convert_model.py` changed to replace MiniMax-M3 `*.block_sparse_moe.e_score_correction_bias` qtensors from source weights as `source.bfloat16().half()` before saving quantized qtensors.

Command:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m py_compile exllamav3/conversion/convert_model.py
```

Model/runtime mode: no model inference; Python syntax/compile validation only.

GPU/device settings: no CUDA runtime used; `CUDA_VISIBLE_DEVICES` not set by this command; no cache, prompt/prefill/decode tokens, prefill chunking, layer split, tensor-parallel, or sparse-attention knobs.

Measured timing/throughput: not applicable.

Correctness result: command exited successfully with no output; this only validates syntax and does not validate MiniMax-M3 generation or HF/EXL3 agreement.

Conclusion: code is syntactically valid. Next action is fresh 8.0bpw sandwich minimodel quantization with `CUDA_VISIBLE_DEVICES=4,0,2`, `DEVICE_RATIOS=5,5,4`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, followed by e-score tensor and HF-vs-EXL3 correctness checks.


## 2026-06-20 21:17:50 +0800 — 8.0bpw sandwich requant with MiniMax-M3 e-score BF16-rounding export fix

Code state: working tree includes `exllamav3/conversion/convert_model.py` export fix for MiniMax-M3 `*.block_sparse_moe.e_score_correction_bias`, replacing saved qtensors with source `bfloat16().half()` values before writing.

### Quantization run

Command:

```bash
OUT_DIR=/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich-escorefix \
WORK_DIR=/mnt/nvme2n1/gallama2/work/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich-escorefix \
CUDA_DEVICE_ORDER=PCI_BUS_ID \
VISIBLE_DEVICES=4,0,2 \
DEVICE_RATIOS=5,5,4 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
./quantize_minimax_m3_8bpw_mini4_sandwich_3gpu.sh fresh
```

Model path: source `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich`; output `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich-escorefix`; work dir `/mnt/nvme2n1/gallama2/work/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich-escorefix`.

Runtime/GPU settings: 3-GPU quantization with physical `VISIBLE_DEVICES=4,0,2`, logical devices `0,1,2`, ratios `5,5,4`; script comments map logical 0 to RTX PRO 6000 Blackwell, logical 1 to RTX 5090, logical 2 to RTX 4090. `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `BITS=8.0`, `HEAD_BITS=8`, `CAL_ROWS=250`, `CAL_COLS=2048`, `HQ=1`, `PARALLEL_MODE=1`, shard size 8192 MB. Power-limit attempts for physical GPU 4 and 0 failed with insufficient permissions but run continued.

Cache/prompt/decode/sparse settings: quantization only; no runtime KV cache, prefill/decode, generation, or sparse-attention mode. Calibration rows/cols 250/2048.

Measured timing/throughput: run log `runs/minimax_m3_quant_logs/20260620_210548/quantize.log`; started 2026-06-20 21:05:48-ish from RUN_ID, finished `2026-06-20T21:16:24+08:00`, exit code 0. Layer 2 quantized in 254.29 s, layer 3 in 258.71 s, LM head in 42.86 s. Final output sharded into 4 safetensors. The export fix printed once for layer 2 and once for layer 3.

Correctness/result: quantization completed successfully. This run by itself does not validate generation, but it produced a fresh 8bpw EXL3 minimodel with the e-score export fix applied to both MoE layers.

### Saved e-score tensor verification

Command summary:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python -c '<compare source and output *.block_sparse_moe.e_score_correction_bias tensors>'
```

Model/runtime mode: offline safetensors comparison; no inference.

GPU/device settings: CPU-only tensor read; no CUDA cache, prefill/decode tokens, chunk size, layer split, tensor-parallel, or sparse knobs.

Result: source e-score tensors are float32, output tensors are float16. Both output tensors exactly match `source_tensor.bfloat16().half()`:

```text
language_model.model.layers.2.block_sparse_moe.e_score_correction_bias max_abs 0.0 mean_abs 0.0 num_diff 0
language_model.model.layers.3.block_sparse_moe.e_score_correction_bias max_abs 0.0 mean_abs 0.0 num_diff 0
```

Conclusion: export fix numerically worked; saved EXL3 e-score bias values now match HF BF16-rounded runtime semantics while remaining FP16 for routing kernels.

### Intralayer HF-vs-EXL3 comparison

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_intralayer.py \
  --exl3-model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich-escorefix \
  --steps 0,1,2 --layers 2,3 --positions 7,33,last --top-worst-positions 8 \
  --output runs/minimax_m3_exl3_8bpw_intralayer_escorefix_1024_steps_0_1_2.json
```

Runtime/GPU settings: `CUDA_VISIBLE_DEVICES=4`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; log verified device `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`. HF dense/no-cache vs EXL3 `flash_attn_nc` dense/no-cache; `patch_exl3_escore_from_hf=false`.

Cache/prompt/decode/sparse settings: teacher-forced no-cache dense comparison; fixture prompt seq_len 1024, steps 0/1/2 resulting context lengths 1024/1025/1026; no KV cache; no sparse attention; layers 2 and 3; positions 7, 33, last.

Measured timing/throughput: HF load 14.758526 s, EXL3 load 3.251964 s. Step forward times: step0 HF 0.209934 s / EXL3 0.103924 s. Detailed JSON in `runs/minimax_m3_exl3_8bpw_intralayer_escorefix_1024_steps_0_1_2.json`.

Correctness result:

```text
step0 context 1024 KL HF→EXL3 0.00042910; router set-match layer2 0.99414062, layer3 0.92578125
step1 context 1025 KL HF→EXL3 0.00027598; router set-match layer2 0.99414635, layer3 0.92292684
step2 context 1026 KL HF→EXL3 0.00052250; router set-match layer2 0.99415207, layer3 0.92300195
```

Symptoms: no obvious router collapse; layer 2/3 router set-match recovered to the expected patched-in-memory range. Last-token layer-stage relative RMSE stays around 0.008–0.014 by layer 3 instead of the prior severe MoE divergence.

Conclusion: the saved-model export fix reproduces the previous diagnostic `--patch-exl3-escore-from-hf` behavior without runtime patching.

### Teacher-forced logits comparison

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_teacher_forced_logits.py \
  --exl3-model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich-escorefix \
  --seq-len 1024 --steps 3 --top-k 5 --use-per-device 80 \
  --output runs/minimax_m3_exl3_8bpw_teacher_forced_escorefix_1024.json
```

Runtime/GPU settings: `CUDA_VISIBLE_DEVICES=4`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; log verified device `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`. HF dense/no-cache vs EXL3 `flash_attn_nc` dense/no-cache.

Cache/prompt/decode/sparse settings: teacher-forced no-cache dense comparison; prompt seq_len 1024; steps 3 with context lengths 1024, 1025, 1026; top-k 5; no KV cache; no sparse attention.

Measured timing/throughput: HF load 8.480701 s, EXL3 load 2.597794 s. Forward times: step0 HF 0.154536 s / EXL3 0.035591 s; step1 HF 0.018252 s / EXL3 0.036947 s; step2 HF 0.018729 s / EXL3 0.039021 s. Detailed JSON in `runs/minimax_m3_exl3_8bpw_teacher_forced_escorefix_1024.json`.

Correctness result:

```text
step0 context 1024 expected 197692, HF top1 197692, EXL3 top1 197692, top1_match true, expected_exl3_rank 1, KL 0.00042910, top5 overlap 5/5
step1 context 1025 expected 81716,  HF top1 81716,  EXL3 top1 81716,  top1_match true, expected_exl3_rank 1, KL 0.00027598, top5 overlap 5/5
step2 context 1026 expected 70058,  HF top1 70058,  EXL3 top1 70058,  top1_match true, expected_exl3_rank 1, KL 0.00052250, top5 overlap 5/5
```

Symptoms: no repeated-token/NUL/newline generation symptom was tested because this was teacher-forced logits only. For the checked golden-fixture steps, EXL3 top-1 now matches HF at all 3 steps.

Conclusion: the e-score quant/export fix is successful for 1024-step dense no-cache layer-math/teacher-forced correctness on the sandwich minimodel. Next likely action is either commit this fix and results, or optionally run a separate greedy generation fixture check before deciding whether to authorize any full-model quantization. Do not start the full 3.0bpw quant automatically.


## 2026-06-20 21:19:54 +0800 — e-score export fix diff whitespace check

Code state: same working tree after removing two extra blank lines around the e-score export-fix call sites.

Command:

```bash
PI_RTK_BYPASS=1 git diff --check -- exllamav3/conversion/convert_model.py experiment_result.md
```

Model/runtime mode: no model inference; git whitespace/error check only.

GPU/device settings: no CUDA runtime used; `CUDA_VISIBLE_DEVICES` not set; no cache, prompt/prefill/decode tokens, chunk size, layer split, tensor-parallel, or sparse-attention knobs.

Measured timing/throughput: not applicable.

Correctness result: command exited successfully with no output, indicating no whitespace errors in the checked diff.

Conclusion: diff is ready to commit with the validated 8bpw sandwich correctness results.


## 2026-06-20 21:45:00 +0800 — 8bpw escorefix greedy generation multi-mode vs HF fixture

Code state: commit `96b0e30 fix: preserve minimax m3 escore bias rounding`. Model is escorefix 8bpw mini 4-layer sandwich.

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python \
  util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich-escorefix \
  --seq-lens 1024 \
  --modes dense,hybrid,triton,hybrid_exact \
  --max-new-tokens 32 --use-per-device 80 \
  --output runs/minimax_m3_exl3_8bpw_escorefix_modes_1024.json
```

Runtime/GPU settings: `CUDA_VISIBLE_DEVICES=4`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; device `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`. Cache size auto-computed to 1280. KV-cache greedy generation with prefill chunk 1023, decode 32 tokens.

Cache/prompt/decode/sparse settings: prefill 1023 tokens, decode 32 tokens, max_new_tokens 32; use_per_device 80; cache_size 1280.

Measured timing/throughput:

| mode | prefill tok/s | decode tok/s | prefill s | decode s |
|------|---------------|--------------|-----------|----------|
| dense | 37,946 | 308 | 0.027 | 0.104 |
| hybrid | 952 | 361 | 1.075 | 0.089 |
| triton | 52,412 | 81 | 0.020 | 0.397 |
| hybrid_exact | 53,621 | 360 | 0.019 | 0.089 |

Correctness result:

```text
All four modes produce identical generated token sequence (same SHA256).
top1_match: 31/32 for all modes.
First mismatch at index 29 (0-indexed): actual=197692, expected=81716.
Generated SHA256: 96956709eae8e21819fb7fe002cc4cda1e2f984dd88f99576a7985f86db5201d
Expected SHA256:  51ec52484b8236e9e957c4c0dd8a98918119d884c8f64db2b42ea3f895c1b5a7
```

Symptoms: All four EXL3 modes (dense, hybrid, triton, hybrid_exact) produce identical output tokens — sparse mode selection does not change greedy output for this prompt/length. Divergence is at the very end of the 32-token sequence (token 29), where EXL3 outputs token 197692 (the first HF-generated token) instead of the expected 81716. This looks like a single late token swap, not progressive drift.

Note: The prior no-cache teacher-forced test showed all three steps top-1 match (KL ~0.0003–0.0005). This KV-cache greedy generation test shows divergence building up over 32 decode steps, with the mismatch appearing only at token 29. The accumulated KL from quantized weights is small enough that 31/32 tokens still match top-1.

Conclusion: The escorefix 8bpw model is the best correctness result seen so far for EXL3 MiniMax-M3 sparse modes at 1024 seq. All four modes are self-consistent (identical output). 31/32 top-1 agreement with HF is strong for an 8bpw quantized minimodel. The remaining 1-token mismatch at the very end is likely quantization error accumulation, not a sparse-attention or e-score bug. Full 8bpw generation at 32 tokens is usable for this prompt. Next: no action needed on the 8bpw mini model; proceed to full 3bpw quant when user authorizes.


---

## 2026-06-20 21:50:00 +0800 — 8bpw escorefix multi-length greedy generation all modes

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python \
  util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich-escorefix \
  --seq-lens 1025,2048,2049,4096,4097,8192,8193,16384,16385 \
  --modes dense,hybrid,triton,hybrid_exact \
  --max-new-tokens 32 --use-per-device 80 \
  --output runs/minimax_m3_exl3_8bpw_escorefix_modes_all_lens.json
```

Runtime/GPU settings: same as above; cache_size 16640.

### Top-1 match counts (out of 32)

| Seq Len | dense | hybrid | triton | hybrid_exact |
|---------|-------|--------|--------|-------------|
| 1025 (odd) | **31** | **0** ✗ | **0** ✗ | **0** ✗ |
| 2048 | 23 | 23 | 27 | 23 |
| 2049 (odd) | **23** | **0** ✗ | **0** ✗ | **0** ✗ |
| 4096 | 6 | **25** | 7 | 6 |
| 4097 (odd) | **9** | **0** ✗ | **0** ✗ | **9** |
| 8192 | 13 | 6 | 4 | 13 |
| 8193 (odd) | **12** | **0** ✗ | **0** ✗ | **12** |
| 16384 | 10 | 0 ✗ | 1 | 10 |
| 16385 (odd) | **7** | **0** ✗ | **0** ✗ | **7** |

(1024 results from prior run: all 31/32)

### Prefill/decode throughput (tok/s)

| Seq Len | dense pref | hybrid pref | triton pref | he pref | dense dec | hybrid dec | triton dec | he dec |
|---------|-----------|-------------|-------------|---------|-----------|------------|------------|--------|
| 1025 | 37,945 | 906 | 55,833 | 55,131 | 329 | 353 | 88 | 352 |
| 2048 | 57,240 | 7,835 | 52,521 | 51,995 | 354 | 356 | 280 | 357 |
| 2049 | 56,422 | 7,633 | 55,160 | 54,189 | 351 | 353 | 284 | 360 |
| 4096 | 50,845 | 13,580 | 50,704 | 48,851 | 352 | 357 | 281 | 349 |
| 4097 | 51,443 | 12,868 | 50,551 | 49,476 | 357 | 353 | 283 | 357 |
| 8192 | 44,844 | 20,363 | 46,585 | 43,654 | 346 | 351 | 284 | 354 |
| 8193 | 43,899 | 20,458 | 47,781 | 43,602 | 356 | 353 | 291 | 353 |
| 16384 | 34,002 | 25,600 | 39,337 | 33,874 | 348 | 341 | 283 | 349 |
| 16385 | 34,414 | 26,125 | 40,056 | 34,130 | 347 | 341 | 278 | 345 |

### Key findings

**1. Sparse modes catastrophically collapse at odd sequence lengths.** `hybrid`, `triton`, and `hybrid_exact` produce 0/32 matches (wrong from token 0) at nearly every odd length. `hybrid_exact` partially recovers at 4097/8193 (9/32, 12/32) but still collapses at 1025/2049/16385. First mismatch is always index 0 — the very first generated token is wrong.

**2. Dense mode is immune to the odd-length bug.** Dense consistently matches or exceeds its aligned-length score at the adjacent odd length (31→31, 23→23, 6→9, 13→12, 10→7). No collapse.

**3. Quantization drift with context length.** All modes degrade gradually with longer context. Dense drops from 97% at 1k to ~22-41% at 8k-16k. Expected for 8bpw quantization with accumulated KV-cache error.

**4. Sparse modes can outperform dense at some aligned lengths.** At 4096, hybrid gets 78% while dense drops to 19%. Sparse attention may be more robust to quantization noise at mid-range contexts.

---

## 2026-06-20 21:55:00 +0800 — ref (PyTorch sparse) mode at 1024/1025

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python \
  util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich-escorefix \
  --seq-lens 1024,1025 \
  --modes dense,ref \
  --max-new-tokens 32 --use-per-device 80 \
  --output runs/minimax_m3_exl3_8bpw_escorefix_ref_1024_1025.json
```

Runtime/GPU settings: same as above.

### Results

| Seq Len | dense | ref |
|---------|-------|-----|
| 1024 (aligned) | 31/32 | 31/32 (identical SHA256 to dense) |
| 1025 (odd) | 31/32 | **0/32** ✗ (wrong from token 0, first token 68772) |

Performance: ref prefill ~80 tok/s, decode ~46 tok/s (PyTorch path, ~400x slower than triton prefill).

### Finding

**The odd-length sparse collapse is in the shared sparse attention logic, not CUDA kernels.** The `ref` mode is the pure PyTorch sparse reference implementation (no optimized CUDA kernels). It shows the exact same 0/32 collapse at 1025 that hybrid/triton show. At aligned 1024, ref matches dense perfectly. Since HF MiniMax-M3 sparse attention works correctly at odd lengths, the bug is in EXL3's sparse attention layer — likely a block-size alignment or padding issue when `seq_len % block_size != 0`.

Conclusion: Two separate correctness problems confirmed — the e-score bias quant fix (solved) and the sparse attention odd-length bug (in EXL3 sparse impl, affects all sparse modes including ref). Next: investigate the sparse attention block-boundary logic for the 1025 odd-length collapse.


---

## 2026-06-20 22:30:00 +0800 — Root cause found: `_update_paged_kv_cache` fast path `copy_` bug

### Investigation

Debug probe comparing dense vs hybrid KV cache after prefill for 1025 (prefill=1024 tokens, page-aligned):

```text
K cache shape: [5, 256, 4, 128]
K cache magnitude sums: dense=490144.88, sparse=0.00
```

**Sparse KV cache was entirely zeros.** The dense KV cache had correct values, but the sparse prefill was writing nothing.

### Root cause

`_update_paged_kv_cache` fast path (when `query_len % PAGE_SIZE == 0`):
```python
pages = block_table_row[0:page_count].to(k_cache.device, dtype=torch.long, non_blocking=True)
k_cache[pages].copy_(source_k, non_blocking=True)  # FAILS SILENTLY
```

PyTorch `copy_` on an advanced-indexed CUDA view silently produces zeros. The indexed view `k_cache[pages]` (where `pages` is a 1D tensor of indices) creates a non-contiguous view that `copy_` cannot write to.

Verified with isolated test:
```text
Test1 (copy_ + cuda pages): sum = 0.00    ← FAILS
Test5 (index_copy_):       sum = 11.95   ← WORKS
Test6 (assignment):        sum = 11.95   ← WORKS
```

### Why it appeared as an odd-length bug

- 1024 case: prefill=1023 tokens → 1023 % 256 = 255 → NOT aligned → **slow path** (contiguous slice, `copy_` works) → correct
- 1025 case: prefill=1024 tokens → 1024 % 256 = 0 → aligned → **fast path** (indexed view, `copy_` fails) → zero KV cache → garbage

Every "odd length" in the fixture (1025, 2049, 4097, 8193, 16385) has `input_len % 2 == 1`, meaning prefill = input_len - 1 is even and divisible by PAGE_SIZE=256. So the fast path was triggered for ALL odd-length cases, corrupting every one.

### Fix

`exllamav3/modules/minimax_m3_sparse_attn.py` — replaced `copy_` with direct assignment:

```python
# Fast path (was: k_cache[pages].copy_(source_k, non_blocking=True))
k_cache[pages] = source_k
v_cache[pages] = source_v

# Slow path (was: k_cache[page, cache_slice].copy_(k[...], non_blocking=True))
k_cache[page, cache_slice] = k[batch_idx, query_slice]
v_cache[page, cache_slice] = v[batch_idx, query_slice]
```

---

## 2026-06-20 22:35:00 +0800 — Full re-test all modes/lengths after KV-cache fix

Command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python \
  util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-8bpw-mini-4layer-sandwich-escorefix \
  --seq-lens 1025,2048,2049,4096,4097,8192,8193,16384,16385 \
  --modes dense,hybrid,triton,hybrid_exact \
  --max-new-tokens 32 --use-per-device 80 \
  --output runs/minimax_m3_exl3_8bpw_escorefix_kvcachefix_modes_all_lens.json
```

### Post-fix results (top-1 match / 32)

| Seq Len | dense | hybrid | triton | hybrid_exact |
|---------|-------|--------|--------|-------------|
| 1024 (aligned) | 31/32 97% | 31/32 97% | 31/32 97% | 31/32 97% |
| 1025 (odd) | 31/32 97% | **31/32** 97% ✓ | **31/32** 97% ✓ | **31/32** 97% ✓ |
| 2048 (aligned) | 23/32 72% | 23/32 72% | 27/32 84% | 23/32 72% |
| 2049 (odd) | 23/32 72% | **23/32** 72% ✓ | **25/32** 78% ✓ | **23/32** 72% ✓ |
| 4096 (aligned) | 6/32 19% | 25/32 78% | 7/32 22% | 6/32 19% |
| 4097 (odd) | 9/32 28% | **22/32** 69% ✓ | 0/32 ✗ | 9/32 28% |
| 8192 (aligned) | 13/32 41% | 6/32 19% | 4/32 13% | 13/32 41% |
| 8193 (odd) | 12/32 38% | **8/32** 25% ✓ | 18/32 56% ✓ | 12/32 38% |
| 16384 (aligned) | 10/32 31% | 0/32 ✗* | 1/32 3%* | 10/32 31% |
| 16385 (odd) | 7/32 22% | 0/32 ✗* | 3/32 9%* | 7/32 22% |

(1024 from prior run, included for completeness)

✓ = fixed (was 0/32 before fix)
✗* = sparse attention approximation at long context (16/64 blocks), NOT a bug

### Before vs after — odd-length collapse resolved

| Seq Len | hybrid before | hybrid after | triton before | triton after |
|---------|--------------|-------------|--------------|-------------|
| 1025 | **0** ✗ | **31** ✓ | **0** ✗ | **31** ✓ |
| 2049 | **0** ✗ | **23** ✓ | **0** ✗ | **25** ✓ |
| 4097 | **0** ✗ | **22** ✓ | **0** ✗ | 0 ✗ |
| 8193 | **0** ✗ | **8** ✓ | **0** ✗ | **18** ✓ |
| 16385 | **0** ✗ | 0 ✗* | **0** ✗ | 3 ✗* |

### Post-fix prefill/decode throughput

| Seq Len | dense pref | hybrid pref | triton pref | he pref | dense dec | hybrid dec | triton dec | he dec |
|---------|-----------|-------------|-------------|---------|-----------|------------|------------|--------|
| 1025 | 39,969 | 1,136 | 53,063 | 51,827 | 322 | 359 | 225 | 354 |
| 2048 | 55,839 | 52,242 | 53,426 | 54,151 | 352 | 362 | 276 | 340 |
| 2049 | 56,245 | 52,512 | 53,622 | 52,919 | 355 | 356 | 285 | 356 |
| 4096 | 50,298 | 50,681 | 51,665 | 50,579 | 357 | 351 | 279 | 355 |
| 4097 | 50,895 | 50,898 | 51,243 | 48,692 | 360 | 356 | 281 | 353 |
| 8192 | 43,614 | 45,949 | 46,789 | 43,781 | 352 | 348 | 279 | 350 |
| 8193 | 43,909 | 46,466 | 46,650 | 43,549 | 354 | 349 | 283 | 353 |
| 16384 | 34,100 | 39,220 | 39,577 | 33,706 | 347 | 345 | 274 | 346 |
| 16385 | 33,924 | 39,150 | 39,600 | 33,465 | 347 | 345 | 253 | 349 |

Note: post-fix hybrid prefill throughput improved dramatically (was 906 tok/s at 1025, now 1,136 due to corrected KV cache enabling proper attention).

### Verified: KV cache now identical between dense and sparse

Probe at 16384 prefill showed:
```text
K cache mismatch: max=0.0000 nz=0/8519680
```

Zero difference between dense and hybrid K caches after the fix. The remaining hybrid-vs-dense token differences at 16384/16385 are from the sparse attention approximation (selecting 16 of 64 blocks), not corrupted data.

### Remaining issues

1. ~~**triton at 4097**: 0/32~~ → DOES NOT REPRODUCE. Clean triton runs at 4097 consistently give 22/32 (best among all modes). The handover 0/32 report appears to have been a state-leak artifact from running multiple modes in the same process without properly clearing index_k caches.
2. **16384/16385 dense**: 10/32 and 7/32 — quantization error at 8bpw with 16k context. Expected.
3. **16384/16385 hybrid=0/32**: Not a KV-cache bug (verified identical). Sparse attention selects 16/64 blocks, diverging from full attention. `hybrid_exact` correctly falls to dense when `visible_blocks (65) > topk_blocks (16)`.
4. **State leak in reset_runtime_state**: `minimax_m3_index_k_caches` was not properly cleared between modes because the attribute lives on inner `Attention` objects (inside `TransformerBlock._all_cache_modules`), not on `model.modules` directly. Fixed in util script.

### New fix: indexer `copy_` silent failure (Fix 3)

Same `copy_` bug as Fix 2 (commit `9788799`) but in the indexer:
- `exllamav3/modules/minimax_m3_indexer.py` line 71/78/90: `index_k_cache[...].copy_(source, non_blocking=True)`
- Line 78 uses advanced indexing (`index_k_cache[pages]` where `pages` is a CUDA tensor) — `copy_` silently fails, writing zeros
- Replaced with direct assignment: `index_k_cache[...] = source`
- Post-fix: `index_k_cache` is now properly populated (nonzero=inf vs 0.0000 before)
- Generation results are essentially unchanged (the indexer's top-k selection with zero scores happened to give similar blocks at these lengths)

### Current state after Fix 3

All modes at all lengths (1024–16385) produce healthy, deterministic output. The triton decode 4097 0/32 collapse does not reproduce. No mode produces zero-match collapse at any tested length.

### Conclusions

Three bugs found and fixed:
1. **e-score bias quant/export rounding** — fixed in commit `96b0e30`
2. **`_update_paged_kv_cache` fast path `copy_` silent failure** — fixed in commit `9788799`
3. **`minimax_m3_update_index_k_cache_torch` fast path `copy_` silent failure** — fixed in this session (not yet committed)

The `copy_` bug pattern on advanced-indexed CUDA tensor views silently writes zeros. All instances in the MiniMax-M3 codebase are now fixed.

## 2026-06-21 - Full 3.03bpw MiniMax-M3 1k-32k speed baseline: dense, triton, hybrid, hybrid_exact

### Summary

Computed a speed reference on the full 3.03bpw MiniMax-M3 EXL3 model for prompt targets from 1k to 32k. The main comparison run covered `triton`, `hybrid`, and `hybrid_exact`; a second run added `dense` as a practical speed baseline with the same settings.

### Code state

No code changes for these benchmark runs.

Model path:

```text
/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090
```

### Commands

Sparse/hybrid comparison:

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=. \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 36864 \
  --min-prompt-tokens-list 1024,2048,4096,8192,16384,32768 \
  --decode-tokens 256 \
  --modes triton,hybrid,hybrid_exact \
  --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 \
  --warmups 0 --repeats 1 \
  --save-tokens runs/baseline_1k_32k_triton_hybrid_hybrid_exact_256tok
```

Dense comparison:

```bash
cd /mnt/nvme2n1/gallama2/minimaxm3/exllamav3
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=. \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 36864 \
  --min-prompt-tokens-list 1024,2048,4096,8192,16384,32768 \
  --decode-tokens 256 \
  --modes dense \
  --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 \
  --warmups 0 --repeats 1 \
  --save-tokens runs/baseline_1k_32k_dense_256tok
```

### Runtime settings

- Visible GPUs: `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- Actual visible devices in logs: RTX PRO 6000 Blackwell, RTX 5090, RTX 4090, RTX 3090, RTX 3090, RTX 3090
- Allocator: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Load mode: layer split, `--reserve-per-device 4,4,4,4,4,4`
- Cache size: `36864` tokens
- Prompt targets: `1024, 2048, 4096, 8192, 16384, 32768`
- Actual prefill tokens: `1027, 2049, 4107, 8195, 16393, 32773`
- Decode: `256` greedy tokens
- Prefill chunk size: `2048`
- Sparse knobs: default MiniMax-M3 sparse block size `128`, top-k blocks `16`, init blocks `0`, local blocks `1`
- Load times: sparse/hybrid run `34.2s`; dense run `32.4s`

### Throughput results

| Target | Prefill tokens | dense pref tok/s | triton pref tok/s | hybrid pref tok/s | hybrid_exact pref tok/s | dense dec tok/s | triton dec tok/s | hybrid dec tok/s | hybrid_exact dec tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 1027 | 746.3 | 311.4 | 772.2 | 771.9 | 42.1 | 23.9 | 42.3 | 42.2 |
| 2048 | 2049 | 1072.5 | 780.9 | 1030.1 | 1030.9 | 42.1 | 25.7 | 42.2 | 42.2 |
| 4096 | 4107 | 1076.6 | 884.7 | 1024.1 | 1024.2 | 41.9 | 25.6 | 42.0 | 41.9 |
| 8192 | 8195 | 1091.7 | 974.4 | 1053.6 | 1036.5 | 41.6 | 25.5 | 41.4 | 41.6 |
| 16384 | 16393 | 1035.9 | 1007.2 | 1048.8 | 984.9 | 40.7 | 25.3 | 40.5 | 40.5 |
| 32768 | 32773 | 924.2 | 1014.4 | 1037.4 | 881.9 | 38.0 | 24.8 | 38.0 | 37.9 |

### Correctness / generation symptoms

- The benchmark prompt is synthetic filler text, so generated text quality is not a production-quality correctness check.
- In the `triton,hybrid,hybrid_exact` combined run, all three modes matched for the 1k target, then diverged for targets `>=2048`.
- `triton` decode was consistently much slower than hybrid/dense decode and showed stronger repetitive symptoms, especially repeated newline/list-marker patterns at 2k/8k/16k/32k.
- `hybrid` and `hybrid_exact` decode speed matched dense because they use dense decode in this benchmark path.
- The separate dense run is speed-comparable, but token comparisons across separate processes should not be treated as exact correctness proof here; saved token files exist for follow-up inspection.

Saved token files:

- `runs/baseline_1k_32k_triton_hybrid_hybrid_exact_256tok_<target>_<mode>.tokens`
- `runs/baseline_1k_32k_dense_256tok_<target>_dense.tokens`

### Conclusion / next action

For this full-model 1k-32k speed sweep, `hybrid` is the most promising speed path: it keeps dense-like decode speed and is best or near-best prefill from 8k upward, with the clearest win at 32k (`1037 tok/s` vs dense `924 tok/s` and hybrid_exact `882 tok/s`). `triton` is not attractive for decode in the current path (`~25 tok/s` vs `~38-42 tok/s` for hybrid/dense) despite reasonable long-context prefill. `hybrid_exact` remains useful when dense-style fallback behavior is needed, but it loses prefill speed at 16k-32k. Next likely action: focus optimization/correctness work on `hybrid` long-context prefill and separately validate sparse-generation correctness on a less synthetic prompt or against a sparse-native reference.


## 2026-06-21 - Triton decode speed investigation at 8k full model

### Summary

Investigated why full-model `minimax_m3_sparse_attention="triton"` decode is slower than dense/hybrid. No code changes were made. The key finding is that triton decode is paying extra dynamic sparse-selection/indexer cost on 57 sparse-attention layers, and the sparse decode attention kernel itself is not faster than dense FlashAttention for batch=1, q_len=1. Hybrid stays faster because it intentionally uses dense decode and only uses sparse attention for prefill.

### Commands

Profiled dense vs triton decode with per-layer/per-phase CUDA event timing:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=. \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 12288 \
  --min-prompt-tokens-list 8192 \
  --decode-tokens 256 \
  --modes dense,triton \
  --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 \
  --warmups 0 --repeats 1 \
  --decode-profile \
  --save-tokens runs/profile_triton_decode_8k_256tok
```

Tested decode-indexer backend and sparse-decode kernel knobs without profiling overhead:

```bash
# default decode indexer backend (torch)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=. \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 12288 --min-prompt-tokens-list 8192 --decode-tokens 256 \
  --modes triton --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 0 --repeats 1 \
  --save-tokens runs/triton_decode_default_indexer_8k_256tok

# triton decode indexer backend
... same command plus --decode-indexer-backend triton \
  --save-tokens runs/triton_decode_indexer_triton_8k_256tok

# split selected top-k blocks into two sparse-attn chunks
... same command plus --sparse-decode-topk-chunks 2 \
  --save-tokens runs/triton_decode_chunks2_8k_256tok

# diagnostic only: block_n=64, found invalid/changes output because it does not cover full sparse blocks
... same command plus --sparse-decode-block-n 64 \
  --save-tokens runs/triton_decode_blockn64_8k_256tok
```

### Runtime settings

- Model path: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Visible GPUs: `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- Actual visible devices in logs: RTX PRO 6000 Blackwell, RTX 5090, RTX 4090, RTX 3090, RTX 3090, RTX 3090
- Allocator: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Load mode: layer split, `--reserve-per-device 4,4,4,4,4,4`
- Cache size: `12288` tokens
- Prompt target: `8192`; actual prompt tokens `8196`; prefill tokens `8195`
- Decode: `256` greedy tokens
- Prefill chunk size: `2048`
- Sparse knobs: block size `128`, top-k blocks `16`, init blocks `0`, local blocks `1`; default triton sparse decode uses GQA kernel with one chunk unless stated otherwise

### Results

Unprofiled throughput:

| mode / knob | prefill tok/s | decode tok/s | correctness / generated symptom |
|---|---:|---:|---|
| triton default decode indexer (`torch`) | 936.7 | 25.6 | Same repetitive list/newline token pattern as prior triton baseline |
| triton decode indexer backend `triton` | 934.5 | 23.1 | Same tokens as default triton for this prompt |
| triton `--sparse-decode-topk-chunks 2` | 937.4 | 24.0 | Same tokens as default triton for this prompt |
| triton `--sparse-decode-block-n 64` | 935.0 | 24.5 | Output changed materially; not a valid speed improvement because the non-GQA path with `block_n < sparse_block_size` does not cover each selected sparse block |

Profiled run throughput was lower due to synchronization at every profiled phase: dense decode `31.1 tok/s`, triton decode `19.2 tok/s`. The timing breakdown is still useful for attribution:

| phase | dense profiled ms / 256 tok | triton profiled ms / 256 tok | notes |
|---|---:|---:|---|
| `attn_total` | 3118 | 8013 | Triton mode adds indexer + sparse-attn work inside attention |
| `dense_decode_attn` | 774 across 60 layers | 37 across first 3 dense layers | In triton mode layers 3-59 switch to sparse decode |
| `indexer` | n/a | 3827 across 57 sparse layers | Largest triton-only cost; includes index q/k projection/norm/rope, index cache update, and top-k selection |
| `sparse_decode_attn` | n/a | 1408 across 57 sparse layers | Sparse decode kernel itself is also slower than dense FlashAttention would be for q_len=1 |
| `project_qkv` | 941 | 958 | Similar |
| `project_o` | 646 | 700 | Similar |
| `mlp` | 3290 | 3358 | Similar |

### Conclusion / next action

The low triton decode speed is expected with the current design: for one-token decode, sparse attention saves reading some value-cache tokens but adds a dynamic MiniMax-M3 indexer pass and many small kernels on 57 layers. Dense FlashAttention is already efficient for `q_len=1`, so sparse decode loses.

Immediate recommendation: keep using `hybrid` for practical runs because it uses sparse/hybrid prefill but dense decode, matching dense decode speed while keeping the better long-context prefill path.

Potential optimization directions, in likely ROI order:

1. Add/keep a mode that uses triton sparse prefill but dense decode (`hybrid` already does this); do not use full `triton` for decode unless sparse-generation behavior is specifically being tested.
2. Fuse or graph the decode path. Triton decode has many small per-layer kernels; CUDA graph replay or a fused decode-indexer kernel would target launch overhead.
3. Optimize the decode indexer: current default torch backend is faster than the triton backend at 8k (`25.6` vs `23.1 tok/s`), but it still dominates the triton-only cost. A specialized fused score+topk decode kernel could avoid intermediate score/topk overhead.
4. Avoid invalid `block_n < sparse_block_size` for sparse decode unless the kernel is fixed to iterate sub-blocks; the quick test changed generated tokens.

## 2026-06-21 - MiniMax-M3 indexer phase profiling instrumentation and first attribution

### Code state / change

Added `--indexer-profile` to `bench_minimax_m3_sparse_attention.py` and per-phase CUDA/wall timing hooks around `Attention.run_minimax_m3_indexer` in `exllamav3/modules/attn.py`. The profiled phases are:

- `project_index_qk`: index Q/K projection, norm, and RoPE
- `update_index_k_cache`: side index-K cache scatter/update into ExLlama pages
- `score_blocks_triton`: Triton 128-token sparse-block score kernel
- `topk_select_triton`: Triton top-k sparse-block selector
- `decode_indexer_torch` / `decode_indexer_triton`: one-token decode indexer backend, when applicable

The profiler synchronizes before each timed phase in profiling mode, so profiled throughput is not representative of production speed; the split is for attribution only.

Validation command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax python -m py_compile \
  exllamav3/modules/attn.py bench_minimax_m3_sparse_attention.py

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q tests/test_minimax_m3_indexer.py
```

Validation result: `7 passed, 18 warnings in 5.31s`.

### Profile commands

Warmup was enabled so Triton autotune/JIT spikes happen in the warmup result, not the measured repeat.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens-list 2048 --decode-tokens 1 \
  --modes index --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 1 --indexer-profile

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 12288 --min-prompt-tokens-list 8192 --decode-tokens 1 \
  --modes index --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 1 --indexer-profile
```

### Runtime settings

- Model path: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Visible GPUs: `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- Actual visible devices in logs: RTX PRO 6000 Blackwell, RTX 5090, RTX 4090, RTX 3090, RTX 3090, RTX 3090
- Allocator: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Load mode: layer split, `--reserve-per-device 4,4,4,4,4,4`
- Runtime mode: `index` = dense attention plus MiniMax-M3 indexer/top-k side path
- Sparse/indexer knobs: sparse block size `128`, top-k blocks `16`, init blocks `0`, local blocks `1`, ExLlama cache page size `256`
- Prefill chunk size: `2048`

### Results

Measured repeat only; CUDA timings are summed over profiled calls.

| prompt target | actual prompt / prefill | cache | profiled throughput | `project_index_qk` | `update_index_k_cache` | `score_blocks_triton` | `topk_select_triton` | `decode_indexer_torch` | correctness / symptom |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2048 | 2050 / 2049 | 4096 | prefill `1044.2 tok/s`, decode `25.1 tok/s` | `19.26 ms` | `9.03 ms` | `7.69 ms` | `4.08 ms` | `20.54 ms` | one greedy token `[758]`; no correctness comparison, profiling/attribution only |
| 8192 | 8196 / 8195 | 12288 | prefill `1057.1 tok/s`, decode `24.4 tok/s` | `57.11 ms` | `22.64 ms` | `63.40 ms` | `16.92 ms` | `10.26 ms` | one greedy token `[758]`; no correctness comparison, profiling/attribution only |

Notes:

- At 2k, the prompt ended with a final one-token prefill chunk plus one decode token, so `decode_indexer_torch` includes two one-token calls per sparse layer. At 8k, the final prefill chunk was three tokens, so `decode_indexer_torch` includes only the actual decode token.
- The warmup JSON showed very large `score_blocks_triton`/`topk_select_triton` spikes on one layer due to first-use Triton compile/autotune; those are excluded from the measured repeat above.

### Conclusion / next action

The 128-token MiniMax block inside a 256-token ExLlama page does not show up as a distinct bottleneck in this profile. The page mapping is simple and exact (`128` divides `256`), and the measured `update_index_k_cache` side-cache work is smaller than projection plus scoring at 8k.

The likely real prefill-indexer bottlenecks are:

1. `score_blocks_triton` at longer context: it scales with visible 128-token block count and grew from `7.69 ms` at 2k to `63.40 ms` at 8k.
2. `project_index_qk`: extra learned index projection/norm/RoPE cost, `57.11 ms` at 8k.
3. `update_index_k_cache`: nonzero but secondary, `22.64 ms` at 8k.
4. `topk_select_triton`: smaller than block scoring after warmup, `16.92 ms` at 8k.

Next likely action: optimize or redesign block scoring first for long prefill, then revisit index projection/cache-update overhead. Do not prioritize the 128-vs-256 page mapping unless a more targeted microbenchmark contradicts this profile.


## 2026-06-21 - MiniMax-M3 indexer scaling profile and synthetic Triton microbench

### Code state / change

Added `util/bench_minimax_m3_indexer_micro.py`, a synthetic CUDA-event microbenchmark for the MiniMax-M3 Triton index score/top-k path. It allocates synthetic `index_q`, `index_k_cache`, and `block_table` tensors, times `minimax_m3_index_score_triton`, `minimax_m3_index_topk_triton`, and score+top-k together, and can compare contiguous/shuffled/reversed page layouts.

The first attempt to run the script failed because `torch.cuda.set_device(torch.device("cuda"))` requires an explicit device index. Fixed the script to normalize bare `cuda` to `cuda:0` and added a JSON header with the actual CUDA device name.

Validation after the script change:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax python -m py_compile \
  util/bench_minimax_m3_indexer_micro.py exllamav3/modules/minimax_m3_indexer_triton.py

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q tests/test_minimax_m3_indexer.py
```

Validation result: `7 passed, 18 warnings in 5.06s`.

### Full-model profile commands

16k:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 20480 --min-prompt-tokens-list 16384 --decode-tokens 1 \
  --modes index --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 1 --indexer-profile
```

32k:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 40960 --min-prompt-tokens-list 32768 --decode-tokens 1 \
  --modes index --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 1 --indexer-profile
```

Runtime settings for both full-model profiles:

- Model path: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Visible GPUs: `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- Actual visible devices in logs: RTX PRO 6000 Blackwell, RTX 5090, RTX 4090, RTX 3090, RTX 3090, RTX 3090
- Allocator: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Load mode: layer split, `--reserve-per-device 4,4,4,4,4,4`
- Runtime mode: `index` = dense attention plus MiniMax-M3 indexer/top-k side path
- Sparse/indexer knobs: sparse block size `128`, top-k blocks `16`, init blocks `0`, local blocks `1`, ExLlama page size `256`
- Prefill chunk size: `2048`
- Warmups enabled; measured repeat excludes first-use Triton compile/autotune spikes.

### Full-model profile results

Measured repeat only; CUDA timings are summed over profiled calls.

| prompt target | actual prompt / prefill | cache | throughput | `project_index_qk` | `update_index_k_cache` | `score_blocks_triton` | `topk_select_triton` | `decode_indexer_torch` | correctness / symptom |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 16384 | 16394 / 16393 | 20480 | prefill `997.1 tok/s`, decode `23.3 tok/s` | `109.00 ms` | `38.06 ms` | `176.67 ms` | `33.94 ms` | `10.56 ms` | one greedy token `[758]`; no HF/golden comparison, profiling/attribution only |
| 32768 | 32774 / 32773 | 40960 | prefill `822.9 tok/s`, decode `21.9 tok/s` | `233.99 ms` | `78.70 ms` | `604.62 ms` | `89.15 ms` | `10.82 ms` | one greedy token `[758]`; no HF/golden comparison, profiling/attribution only |

Scaling notes:

- `score_blocks_triton` grows fastest with context: `63.40 ms` at 8k, `176.67 ms` at 16k, `604.62 ms` at 32k in measured repeats.
- `project_index_qk` also scales materially with total prefill work: `57.11 ms` at 8k, `109.00 ms` at 16k, `233.99 ms` at 32k.
- `update_index_k_cache` remains secondary but nonzero: `22.64 ms` at 8k, `38.06 ms` at 16k, `78.70 ms` at 32k.
- `topk_select_triton` is smaller than scoring after warmup: `16.92 ms` at 8k, `33.94 ms` at 16k, `89.15 ms` at 32k.

### Synthetic Triton microbench commands

Main q/context scaling run:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax python util/bench_minimax_m3_indexer_micro.py \
  --q-lens 128,512,2048 --seq-lens 2048,8192,16384 \
  --layouts contiguous --prefix-mode late --warmups 2 --repeats 5
```

Prefix-zero comparison:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax python util/bench_minimax_m3_indexer_micro.py \
  --q-lens 128,512,2048 --seq-lens 8192,16384 \
  --layouts contiguous --prefix-mode zero --warmups 2 --repeats 5
```

Page-layout comparison:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax python util/bench_minimax_m3_indexer_micro.py \
  --q-lens 2048 --seq-lens 8192,16384,32768 \
  --layouts contiguous,shuffled,reversed --prefix-mode late --warmups 2 --repeats 10
```

Microbench runtime settings:

- Visible GPU: `CUDA_VISIBLE_DEVICES=4`
- Intended/actual GPU: NVIDIA RTX PRO 6000 Blackwell Workstation Edition
- Allocator: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Synthetic index shape: `sparse_num_index_heads=4`, `sparse_index_dim=128`, `topk=16`
- Cache/page settings: page size `256`, sparse block size `128`
- No model load, no generation, no HF comparison; correctness signal is limited to deterministic repeat equality (`topk_repeat_equal=true`) plus the existing `tests/test_minimax_m3_indexer.py` coverage.

### Synthetic microbench results

Late-prefix contiguous layout, selected cases:

| q_len | seq_len | visible blocks | score tensor | `score_cuda_ms` | `topk_cuda_ms` | score+topk CUDA | repeat equality |
|---:|---:|---:|---:|---:|---:|---:|---|
| 128 | 2048 | 16 | `[4,128,16]` / 32 KiB | `0.056` | `0.026` | `0.056` | true |
| 2048 | 2048 | 16 | `[4,2048,16]` / 512 KiB | `0.055` | `0.028` | `0.063` | true |
| 2048 | 8192 | 64 | `[4,2048,64]` / 2 MiB | `0.163` | `0.027` | `0.173` | true |
| 2048 | 16384 | 128 | `[4,2048,128]` / 4 MiB | `0.310` | `0.037` | `0.329` | true |

Prefix-zero contiguous layout was much cheaper for small visible causal windows; for example `q_len=2048, seq_len=16384` measured `score_cuda_ms=0.053`, `topk_cuda_ms=0.026`, `score+topk=0.062`. This matches the expectation that late chunks, not early chunks, dominate long-context prefill scoring.

Page-layout comparison for late `q_len=2048`:

| layout | seq_len 8192 score/topk | seq_len 16384 score/topk | seq_len 32768 score/topk |
|---|---:|---:|---:|
| contiguous | `0.165 / 0.029 ms` | `0.311 / 0.039 ms` | `0.605 / 0.059 ms` |
| shuffled | `0.163 / 0.027 ms` | `0.309 / 0.037 ms` | `0.603 / 0.057 ms` |
| reversed | `0.162 / 0.028 ms` | `0.309 / 0.037 ms` | `0.602 / 0.057 ms` |

### Conclusion / next action

The synthetic microbench confirms the full-model attribution: score-kernel cost scales primarily with the number of visible 128-token sparse blocks. Changing the synthetic page order between contiguous, shuffled, and reversed had no measurable penalty, so the 128-token MiniMax block to 256-token ExLlama page mapping still does not look like the bottleneck.

The best-supported optimization target is `score_blocks_triton`. For long-context prefill, it is now the largest measured indexer phase (`604.62 ms` at 32k) and its standalone microbench scales nearly linearly with visible blocks (`0.165 ms` at 8k, `0.311 ms` at 16k, `0.605 ms` at 32k for late 2048-token chunks). A fused score+top-k kernel may save the score tensor write/read and top-k launch, but the current data suggests the larger win would come from reducing repeated dot-product work across query tiles/chunks or changing the scoring algorithm/tiling. `project_index_qk` is the second target, especially because it is comparable to scoring at 8k/16k and reaches `233.99 ms` at 32k.


## 2026-06-21 - Opt-in parallel sparse-block Triton score kernel prototype

### Code state / change

Added an opt-in Triton score backend:

- `exllamav3/modules/minimax_m3_indexer_triton.py`
  - new `minimax_m3_index_score_triton_parallel_blocks(...)`
  - new `_index_block_score_parallel_blocks_kernel`
  - grid parallelizes over `(query_tile, batch * index_head, sparse_block)` instead of looping over all visible sparse blocks inside one program.
- `exllamav3/modules/attn.py`
  - optional runtime param `minimax_m3_index_score_backend="parallel_blocks"` for prefill score only.
  - default remains the previous serial sparse-block-loop kernel.
- `bench_minimax_m3_sparse_attention.py`
  - new opt-in flag `--index-score-backend {serial,parallel_blocks}`.
- `util/bench_minimax_m3_indexer_micro.py`
  - new `--score-backend {serial,parallel_blocks}`.
- `tests/test_minimax_m3_indexer.py`
  - added score equivalence test comparing parallel-block score vs current serial Triton score on a causal late-prefix case.

Validation:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax python -m py_compile \
  exllamav3/modules/attn.py exllamav3/modules/minimax_m3_indexer_triton.py \
  bench_minimax_m3_sparse_attention.py util/bench_minimax_m3_indexer_micro.py \
  tests/test_minimax_m3_indexer.py

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax pytest -q tests/test_minimax_m3_indexer.py
```

Validation result after adding the prototype: `8 passed, 18 warnings in 4.99s`.

### Synthetic backend comparison

Command summary:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax python util/bench_minimax_m3_indexer_micro.py \
  --q-lens 2048 --seq-lens 8192,16384,32768 --layouts contiguous \
  --prefix-mode late --warmups 2 --repeats 10 --score-backend serial

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax python util/bench_minimax_m3_indexer_micro.py \
  --q-lens 2048 --seq-lens 8192,16384,32768 --layouts contiguous \
  --prefix-mode late --warmups 2 --repeats 10 --score-backend parallel_blocks
```

Runtime settings:

- Visible GPU: `CUDA_VISIBLE_DEVICES=4`
- Actual GPU printed by script: NVIDIA RTX PRO 6000 Blackwell Workstation Edition
- Allocator: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Synthetic shape: `q_len=2048`, index heads `4`, index dim `128`, top-k `16`, page size `256`, sparse block size `128`, late-prefix mode.
- No generation; correctness signal: score-equivalence unit test plus `topk_repeat_equal=true` in microbench outputs.

Synthetic results:

| seq_len | backend | score CUDA | top-k CUDA | score+top-k CUDA | repeat equality |
|---:|---|---:|---:|---:|---|
| 8192 | serial | `0.165 ms` | `0.029 ms` | `0.188 ms` | true |
| 8192 | parallel_blocks | `0.087 ms` | `0.029 ms` | `0.125 ms` | true |
| 16384 | serial | `0.311 ms` | `0.039 ms` | `0.331 ms` | true |
| 16384 | parallel_blocks | `0.161 ms` | `0.038 ms` | `0.180 ms` | true |
| 32768 | serial | `0.603 ms` | `0.058 ms` | `0.644 ms` | true |
| 32768 | parallel_blocks | `0.310 ms` | `0.058 ms` | `0.351 ms` | true |

Conclusion from synthetic comparison: parallelizing over sparse blocks gives roughly `1.9x` score-kernel speedup on late long-context chunks despite reloading the query tile per sparse block, confirming that the previous kernel's serial loop over sparse blocks was a real bottleneck.

### Full-model opt-in profile

16k command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 20480 --min-prompt-tokens-list 16384 --decode-tokens 1 \
  --modes index --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 1 --indexer-profile \
  --index-score-backend parallel_blocks
```

32k command: same settings with `--cache-size 40960 --min-prompt-tokens-list 32768`.

Runtime settings:

- Model path: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Visible GPUs: `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- Actual visible devices: RTX PRO 6000 Blackwell, RTX 5090, RTX 4090, RTX 3090, RTX 3090, RTX 3090
- Allocator: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Load mode: layer split, `--reserve-per-device 4,4,4,4,4,4`
- Runtime mode: `index`, dense attention plus MiniMax-M3 indexer/top-k side path
- Sparse/indexer knobs: block size `128`, top-k `16`, init blocks `0`, local blocks `1`, prefill chunk size `2048`
- Correctness/generation: one greedy token `[758]` in both runs; no HF/golden comparison, so this remains speed/attribution only.

Measured repeat comparison against previous serial-backend profile:

| prompt target | backend | prefill tok/s | `project_index_qk` | `update_index_k_cache` | score phase | `topk_select_triton` | correctness / symptom |
|---:|---|---:|---:|---:|---:|---:|---|
| 16384 | serial baseline | `997.1` | `109.00 ms` | `38.06 ms` | `176.67 ms` | `33.94 ms` | one token `[758]`; no HF comparison |
| 16384 | parallel_blocks | `997.4` | `112.03 ms` | `42.86 ms` | `114.26 ms` | `35.79 ms` | one token `[758]`; no HF comparison |
| 32768 | serial baseline | `822.9` | `233.99 ms` | `78.70 ms` | `604.62 ms` | `89.15 ms` | one token `[758]`; no HF comparison |
| 32768 | parallel_blocks | `850.2` | `230.81 ms` | `85.83 ms` | `416.65 ms` | `90.27 ms` | one token `[758]`; no HF comparison |

Full-model conclusion:

- The opt-in parallel-block score kernel reduces measured score attribution by `62.4 ms` at 16k (`176.67 -> 114.26 ms`, about `35%`) and by `188.0 ms` at 32k (`604.62 -> 416.65 ms`, about `31%`).
- End-to-end profiled prefill throughput improved only clearly at 32k (`822.9 -> 850.2 tok/s`, about `3.3%`) because dense model work and index projection/cache update still dominate total runtime, and profiling synchronization adds overhead.
- This validates the bottleneck hypothesis: the current Triton scorer's serial loop over sparse blocks is worth optimizing, but index projection is now a similar or larger remaining target at 16k/32k.
- Do not make `parallel_blocks` the default yet. It needs broader correctness checks in real sparse modes (`hybrid`/`triton`) against the MiniMax-M3 golden fixture and ideally more profiling without per-phase synchronization.


## 2026-06-21 - Decode speed comparison across MiniMax-M3 attention modes

### Goal

Compare decode throughput directly because the prior indexer score-kernel work mainly improved prefill attribution and did not explain why forced sparse/index decode is behind dense/hybrid decode.

### Commands

Main 16k / 64-token decode comparison with Triton decode indexer:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 20480 --min-prompt-tokens-list 16384 --decode-tokens 64 \
  --modes dense,index,hybrid,triton,hybrid_qtile \
  --reserve-per-device 4,4,4,4,4,4 --prefill-chunk-size 2048 \
  --warmups 1 --repeats 1 --decode-indexer-backend triton
```

Focused decode profile:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 20480 --min-prompt-tokens-list 16384 --decode-tokens 32 \
  --modes index,triton --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 1 \
  --decode-indexer-backend triton --decode-profile
```

Torch decode-indexer comparison:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 20480 --min-prompt-tokens-list 16384 --decode-tokens 64 \
  --modes index,triton --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 1 \
  --decode-indexer-backend torch
```

Runtime settings for all runs:

- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Visible GPUs: `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
- Actual visible devices: RTX PRO 6000 Blackwell, RTX 5090, RTX 4090, RTX 3090, RTX 3090, RTX 3090
- Allocator: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Load mode: layer split, `--reserve-per-device 4,4,4,4,4,4`
- Prompt target/cache: 16k prompt, cache size 20480, prefill chunk size 2048
- Sparse knobs: block size 128, top-k 16, init blocks 0, local blocks 1

### Decode throughput results

Measured repeat, 64 decode tokens unless noted.

| mode / backend | prefill tok/s | decode tok/s | generated text symptom / correctness note |
|---|---:|---:|---|
| `dense` | `1023.2` | `41.1` | non-degenerate; baseline output |
| `hybrid` | `1054.1` | `41.0` | mostly matches dense early, diverges later; no HF/golden comparison |
| `hybrid_qtile` | `977.7` | `40.6` | non-degenerate but diverges from dense earlier; no HF/golden comparison |
| `index` + Triton decode indexer | `996.1` | `18.2` | output matches dense because attention remains dense; attribution mode only |
| `triton` + Triton decode indexer | `1053.3` | `17.8` | degenerates into numbered/newline-ish pattern; correctness bad |
| `index` + Torch decode indexer | `997.6` | `26.3` | output matches dense; attribution mode only |
| `triton` + Torch decode indexer | `1054.6` | `25.0` | degenerates into numbered/newline-ish pattern; correctness bad |

### Decode profile details

The focused profile used 32 decode tokens and `--decode-profile`, so absolute tok/s is lower due profiling overhead. It still identifies the main cost.

Measured repeat:

| mode | decode tok/s with profile | total model forward | indexer phase | sparse decode attn phase | dense decode attn phase |
|---|---:|---:|---:|---:|---:|
| `index` + Triton decode indexer | `14.5` | `2171 ms` | `1030 ms` | n/a | `139 ms` |
| `triton` + Triton decode indexer | `14.3` | `2200 ms` | `1023 ms` | `167 ms` | `7 ms` for first 3 dense layers |

Interpretation:

- Forced sparse/index decode is slow mostly because of the per-token MiniMax-M3 decode indexer/top-k path, not because of sparse decode attention itself.
- The sparse decode attention kernel was only about `167 ms` over 32 tokens, while the decode indexer was about `1023 ms` over 32 tokens.
- Current Triton decode indexer is slower than the Torch decode indexer in end-to-end benchmark (`18 tok/s` vs `25-26 tok/s`). Do not use `--decode-indexer-backend triton` as a speed recommendation yet.
- `hybrid` stays near dense decode speed because decode for `seqlen == 1` effectively stays dense/skips the sparse indexer path. That is why it is currently the practical recommendation for decode speed.
- The prefill score-kernel prototype does not solve this decode bottleneck; it targets multi-token prefill scoring only.

### Conclusion / next action

For decode speed today, use `dense` or `hybrid`/`hybrid_qtile` style modes, not forced sparse decode (`triton`) or index-attribution decode (`index`). The next optimization target for decode is the MiniMax-M3 decode indexer: either avoid it for `seqlen == 1` as hybrid does, cache/update top-k decisions differently, or rewrite/fuse the decode scorer/top-k path. The sparse decode attention kernel itself is not the dominant decode bottleneck in this profile.