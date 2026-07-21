# Handover: MiniMax-M3 chat-template thinking vs prompt-cache reuse

Date: 2026-06-21

## User question

The user suspects hybrid prefill is slow because long chats may be recomputing old context. They specifically asked whether MiniMax-M3 HF `apply_chat_template` + interleaved thinking can break prompt-cache reuse.

They are running Gallama on port 8000, backed by MiniMax-M3 on port 8001. Example server logs include fields like:

```text
pref ... | in 60461 | out 33 | ... | cache_tok 60460 | cache_pg 236
```

## Running server observed

Process snapshot from `ps -ef | grep -E 'gallama|uvicorn|python' | grep -v grep`:

- Launcher: `/home/remichu/miniconda3/envs/exl_minimax/bin/gallama run minimax-m3`
- Worker: `/home/remichu/work/ML/gallama/src/gallama/app.py --detached --port 8001`
- Model: `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`
- Aliases: `local-chat`, `local`
- Cache size/max seq len: `164000`
- Backend: `exllamav3`
- Env includes:
  - `CUDA_DEVICE_ORDER=PCI_BUS_ID`
  - `CUDA_VISIBLE_DEVICES=4,0,2,1,3,5`
  - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  - `EXLLAMAV3_MINIMAX_M3_SPARSE_ATTENTION=hybrid`
- Backend extra args: `max_batch_size=4`, `max_chunk_size=4096`

`curl http://127.0.0.1:8000/v1/models` returned models including `minimax-m3`, `local-chat`, and `local`.

## Important template facts

MiniMax-M3 has a local HF Jinja template:

```text
/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090/chat_template.jinja
```

Key tokens/behavior:

- Thinking tags are **`<mm:think>` / `</mm:think>`**, not plain `<think>`.
- Template uses kwarg **`thinking_mode`** with values `enabled`, `disabled`, `adaptive`.
- Gallama probes this and maps request reasoning into `thinking_mode` in:
  - `/home/remichu/work/ML/gallama/src/gallama/backend/llm/prompt_engine/pe_transformers.py`
  - Lines around 441 set `template_kwargs["thinking_mode"] = "enabled" if enable_thinking else "disabled"`.
- If using raw HF directly, use:

```py
tokenizer.apply_chat_template(messages, add_generation_prompt=True, thinking_mode="disabled")
# or thinking_mode="enabled"
```

Do **not** rely on `enable_thinking` for this template unless a wrapper maps it.

## Core template behavior for assistant history

In `chat_template.jinja`, assistant turns are rendered as:

1. Start assistant role:

```jinja
{{- bos_token ~ 'ai' ~ '\n' }}
```

2. Extract reasoning:

- If `message.reasoning_content` is a string, use it.
- Else if `</mm:think>` appears in `message.content`, split content and extract text between `<mm:think>` and `</mm:think>`.
- Else no reasoning.

3. Render:

- If reasoning exists:

```text
<mm:think>{reasoning}</mm:think>{content}
```

- If no reasoning exists:

```text
</mm:think>{content}
```

That means if a previous assistant turn originally generated:

```text
]~b]ai
<mm:think>hidden reasoning</mm:think>final answer[e~[
```

but the next request stores only visible content:

```py
{"role": "assistant", "content": "final answer"}
```

then the next rendered prompt contains:

```text
]~b]ai
</mm:think>final answer[e~[
```

The prompt diverges at the first token after the assistant role header: `<mm:think>` vs `</mm:think>`.

## Answer to the cache question

If chat history is:

```text
user1 -> assistant1 -> user2 -> assistant2 -> user3
```

then cache reuse for a new request proceeds only until the **first token mismatch** vs a cached sequence.

So:

- If assistant1 was replayed exactly, and assistant2 is the first turn where hidden thinking was stripped, cache should reuse through `user2` and the assistant2 role header, then stop at assistant2 `<mm:think>` vs `</mm:think>`.
- If assistant1 thinking was also stripped, cache stops earlier: before assistant1 thinking.
- Cache is page-based (`PAGE_SIZE=256`) plus ExLlamaV3 has a partial-page reuse path, so logs can show cached tokens not exactly a multiple of 256.
- It cannot resync at the later final answer because page hashes are chained by previous page hash.

Best reuse requires storing/replaying prior assistant reasoning exactly, either as:

```py
{
  "role": "assistant",
  "reasoning_content": exact_reasoning,
  "content": final_answer,
}
```

or as raw content including:

```text
<mm:think>exact_reasoning</mm:think>final_answer
```

The `reasoning_content` form is cleaner.

## Simulation already run

A one-off simulation was run with the real HF tokenizer/template from the EXL3 model path. It rendered three transcript variants and compared token IDs using `PAGE_SIZE=256`.

Command summary:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python - <<'PY'
from transformers import AutoTokenizer
PAGE=256
model_dir='/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090'
tok=AutoTokenizer.from_pretrained(model_dir)
# render with apply_chat_template(..., add_generation_prompt=True, thinking_mode='enabled')
# compare token common prefix and expected cached pages/tokens
PY
```

Results:

```text
CASE assistant1 exact, assistant2 final-only
base_len 1923 variant_len 1596
common_prefix_tokens 1568 full_pages 6 partial_match 32 expected_cached_tokens 1568
first_diff_index 1568 base_id 200059 '<mm:think>' variant_id 200060 '</mm:think>'
base_window: ' red blue green yellow orange. [e~[\n]~b]ai\n<mm:think>assistant two hidden reasoning. r2 r2 r2 r2 r2 r2 r2'
var_window : ' red blue green yellow orange. [e~[\n]~b]ai\n</mm:think>assistant two final answer. [e~[\n]~b]user\nTurn 3 user asks a short follow'

CASE assistant1 final-only too, assistant2 final-only
base_len 1923 variant_len 1429
common_prefix_tokens 898 full_pages 3 partial_match 130 expected_cached_tokens 898
first_diff_index 898 base_id 200059 '<mm:think>' variant_id 200060 '</mm:think>'
base_window: ' alpha beta gamma delta epsilon. [e~[\n]~b]ai\n<mm:think>assistant one hidden reasoning. r1 r1 r1 r1 r1 r1 r1'
var_window : ' alpha beta gamma delta epsilon. [e~[\n]~b]ai\n</mm:think>assistant one final answer. [e~[\n]~b]user\nTurn 2 user. red blue green'

CASE assistant2 via reasoning_content field
base_len 1923 variant_len 1923
common_prefix_tokens 1923 full_pages 7 partial_match 131 expected_cached_tokens 1923
identical through shorter input
```

Conclusion from simulation:

- The user’s expectation is correct **only if all earlier assistant turns are replayed exactly**.
- Using `reasoning_content` reproduces the same token stream as raw `<mm:think>...</mm:think>` content in this test.
- Stripping reasoning forces recompute from the first stripped-thinking assistant turn onward.

## API attempts already done

Responses API works:

```py
from openai import OpenAI
c = OpenAI(base_url='http://127.0.0.1:8000/v1', api_key='test')
r = c.responses.create(model='local', input='Say OK only.', max_output_tokens=5)
```

It returned output and usage, but Responses usage currently reported `input_tokens_details.cached_tokens: 0` even on repeated long prompts. This appears to be a Gallama response-format limitation: backend logs have `cache_tok`, but the Responses usage object is constructed without cached-token details.

The cache stats are generated in backend result and logged here:

- `/home/remichu/work/ML/gallama/src/gallama/backend/llm/engine/exllamav3/exllamav3.py`
  - lines around 1109-1117 set `GenerationStats(cached_pages=result["cached_pages"], cached_tokens=result["cached_tokens"])`
- `/home/remichu/work/ML/gallama/src/gallama/api_response/chat_response.py`
  - lines around 100-122 format logs with `cache_tok` / `cache_pg`

But Responses formatter usage does not currently propagate cached tokens.

## Suggested next steps for new session

1. Decide whether to use log observation or patch Gallama to expose cached tokens in Responses usage.

2. If patching Gallama is OK, likely change:

```text
/home/remichu/work/ML/gallama/src/gallama/api_response/api_formatter.py
```

`ResponsesFormatter.format_usage()` currently only receives input/output/total tokens and returns `ResponseUsage(...)` without cached token details. Need thread `gen_stats.cached_tokens` into response usage or add metadata.

3. Alternatively use `/dev/pts/0`/terminal manually: run three API calls with unique request markers and watch Gallama terminal logs for `cache_tok`:

- warm full transcript with assistant2 `<mm:think>...</mm:think>`
- repeat exact transcript: should be near full prompt cached
- stripped assistant2 transcript: should cache only through pre-thinking boundary
- `reasoning_content` transcript: should match full transcript cache if API preserves that field through request parsing

4. Be careful: if assistant1 reasoning is stripped too, the first mismatch will be at assistant1, not assistant2.

5. Stable backend mode is currently hybrid via env:

```text
EXLLAMAV3_MINIMAX_M3_SPARSE_ATTENTION=hybrid
```

Hybrid itself skips sparse/indexer on decode. Slow “prefill again” is likely prompt-cache mismatch, not hybrid decode recomputing from the beginning.
