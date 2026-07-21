# GLM-5.2 Gallama Serving Corruption: Partial Prompt Cache and Request-Overlap Investigation

**Date:** 2026-07-11  
**Status:** Reproduced correctness failure; root-cause attribution needs one controlled post-config A/B  
**Audience:** ExLlamaV3/Gallama/GLM sparse-attention experts  
**Severity:** Production-blocking for long-lived Pi conversations; no CUDA crash, but generated reasoning and visible text can silently become gibberish

## Executive summary

GLM-5.2 3.0bpw MUL1 can answer a roughly 35.8k-token Pi conversation coherently
for one turn and then collapse during the next substantive turn. The failure
begins inside model reasoning: initially relevant prose transitions into
repeated number-like/list fragments, then the visible answer degenerates in the
same way. The server remains healthy and reports no CUDA, OOM, placement, or
HTTP error.

Two concrete serving hazards were present:

1. The production Gallama `glm-5.2` profile omitted the already validated GLM
   setting `use_partial_prompt_cache: false`. Gallama therefore defaulted
   partial-page K/V prefix reuse back to `true`. An earlier 2026-07-06
   investigation reproduced later-request `</think>` repetition and garbage
   specifically when this partial-page path remained enabled.
2. A separate short `Say Ok` request was routed to the same model port while the
   failed Pi response was still streaming, despite the profile declaring
   `max_concurrent_requests: 1`. Shared per-module GLM sequence/indexer state may
   not be safe under overlapping requests or cancellation.

The quant itself is not globally corrupt: cold and mostly cold 35.9k Pi replays
were coherent, and a fully cached short turn immediately before the failure was
also coherent. The immediate workaround is expected to retain almost all prompt
cache benefit:

```yaml
backend_extra_args:
  use_prompt_cache: true
  use_partial_prompt_cache: false
```

This keeps complete 256-token page reuse and recomputes only the unmatched tail
of at most 255 tokens. This workaround and strict single-client isolation have
not yet been applied to the production profile for the decisive rerun.

## User-visible failure

Latest clean-branch Pi session:

```text
/home/remichu/.pi/agent/sessions/--home-remichu--/
2026-07-11T10-18-21-986Z_019f50af-6da2-7299-a2e3-b39494676f47.jsonl
```

The relevant user prompt was:

```text
what is your honest opinion about our proposal so far
```

The response began correctly:

```text
The user is asking for my honest opinion about their agent system design so far.
...
Strengths:
- herdr + pi is a pragmatic, observable setup
- The tools work well for direct task delegation
- /model hot-swap is genuinely useful
```

It then collapsed inside reasoning:

```text
- /model is the question2.1. Let me about the
-1. The user is a2. Let me think1.0:2. ...
OK let's.1.2. The1.0.2. is0. ...
```

Visible text was also corrupted:

```text
Honest opinion, not3. I'll give. give you my honest assessment.
...
1.4. **2.5.2.0.2.2.2.2. Let2.2a2.4d>.1.2b1.1.
```

The user aborted the response. Pi recorded `stopReason=aborted`; Gallama logged
the corresponding client disconnection. This is not a display/parser-only
artifact because malformed content exists in both Pi's structured `thinking`
and `text` blocks.

## Model and serving configuration

### Model

```text
/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1
```

- GLM-5.2 `GlmMoeDsa`, 744B MoE + MLA + DSA
- EXL3 3.0bpw MUL1 production quant
- `EXL3_INT8_GEMV=1`

### Runtime

- Conda environment: `/home/remichu/miniconda3/envs/exl_glm`
- Torch 2.12.1 + CUDA 13.2
- Gallama manager: port 8000
- Detached model worker: port 8001
- Tmux session: `glm52-3bpw-repro`
- Launch log:
  `/home/remichu/logs/glm52-3bpw-repro-exlglm-launch-20260711.log`
- App log:
  `/home/remichu/logs/glm52-3bpw-repro-exlglm-app-20260711.log`

### Cache, placement, and hardware

- `max_seq_len=256000`
- `cache_size=256000`
- FP16 paged latent cache
- `max_batch_size=1`
- `max_concurrent_requests=1`
- `max_chunk_size=2048`
- Exact placement:
  `GLM/glm5_2_placement_8gpu_3bpw_256k.yaml`
- Layer split: `25/22/6/5/5/5/5/5`
- Logical GPUs: RTX PRO 6000 x2, RTX 5090, RTX 4090, RTX 3090 x4
- UUID-pinned `CUDA_VISIBLE_DEVICES`
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

### Sparse stack

Relevant production settings:

```text
GLM_MLA_MODE=latent
GLM_MLA_B12X_LATENT=1
GLM_MLA_B12X_EXTEND=1
GLM_DSA_SPARSE=1
GLM_DSA_PREFILL_GATHER=1
GLM_DSA_GATHER=1
GLM_DSA_GATHER_MIN_CTX=32768
GLM_DSA_GATHER_BOUNDS_CHECK=1
GLM_IDX_PREFILL_QUERY_TILE=512
GLM_IDX_PREFILL_KEY_TILE=8192
GLM_MLA_LATENT_QSUB=16
GLM_MLA_DECODE_EINSUM_FP16=1
GLM_MLA_DECODE_BMM=1
GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=0
GLM_B12X_DECODE_GRAPH=1
GLM_IDX_DECODE_GRAPH=1
GLM_DECODE_SEGMENT_GRAPH=0
GLM_PREFILL_PIPELINE=1
GLM_PREFILL_PIPELINE_GRAPH=0
GLM_PREFILL_PIPELINE_SYNC_SEGMENT=1
EXL3_GEMV_BSZ1=1
EXL3_INT8_GEMV=1
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2
```

The 35.8k context crosses `GLM_DSA_GATHER_MIN_CTX=32768`, so decode uses the
sparse gather path rather than the short-context dense fallback.

## Prompt-cache behavior

ExLlamaV3 divides prompt cache into 256-token pages.

### Full-page reuse

Complete pages are content-hashed and reused. This path is required for
practical long-lived conversations and was previously validated for GLM when
partial-page copying is disabled.

The coherent turn immediately before the failure reported:

```text
cache_tok=35584
cache_pg=139
```

This is exactly:

```text
139 pages * 256 tokens/page = 35584 tokens
```

### Partial-page reuse

After full-page matching, `Job.prepare_prefill()` can search all cached pages
for a matching prefix shorter than one page and copy that K/V fragment into the
new request's next page. This is controlled by:

```text
use_prompt_cache
use_partial_prompt_cache
```

Current code locations:

- Gallama defaults both switches to `true` in
  `src/gallama/backend/llm/engine/exllamav3/exllamav3.py`, in
  `ModelExllamaV3.__init__`.
- Gallama passes both switches into every `AsyncJob`.
- ExLlamaV3's partial-page matcher/copy path is in
  `exllamav3/generator/job.py`, around `Job.prepare_prefill()` lines 1289-1299.

The production `glm-5.2` profile currently omits both switches, so effective
behavior is:

```yaml
use_prompt_cache: true
use_partial_prompt_cache: true
```

The validated temporary correctness profile contains:

```yaml
use_prompt_cache: true
use_partial_prompt_cache: false
```

## Prior known failure: 2026-07-06

The earlier Gallama conversation-correctness investigation found:

- Disabling only full-page reuse did not stop sequential request corruption.
- Logs still showed cached prompt tokens from the separate partial-page prefix
  scan.
- Later short requests repeated `</think>` and `<<=` until the output limit.
- Disabling both paths restored coherent Anthropic and OpenAI responses.
- Full-page reuse was then re-enabled while partial reuse stayed disabled.
- Two identical 1092-token requests reused 1024 full-page tokens on request 2;
  both returned coherent `OK.` responses.

The refined conclusion at that time was: full-page prompt caching is safe and
necessary, while partial-page K/V prefix copying is unsafe for GLM serving.

That safeguard was present in `glm-5.2-correctness-16k` but was not copied into
the newer production 3.0bpw `glm-5.2` profile.

## Timeline and measurements

| Turn | Context/cache | Result | Prefill | TTFT | Decode |
|---|---|---|---:|---:|---:|
| Direct 26-token smoke | cold | coherent: `2 + 2 equals 4.` | 65.4 tok/s | 0.40s | 23.7 tok/s |
| Pi replay, 35926 input | mostly cold | coherent: exactly `ACK` | 1242.6 tok/s | 28.91s | 16.0 tok/s |
| Pi replay, 35931 input | only 3328 cached | coherent, referenced prior document | 1322.4 tok/s | 27.17s | 18.5 tok/s |
| User `thanks`, 35825 input | 35584 cached / 139 pages | coherent | 22522.7 effective tok/s | 1.59s | 18.6 tok/s |
| User asks substantive opinion | large shared prefix; partial reuse enabled | **FAIL**, reasoning and text degenerate | N/A: disconnected | N/A | N/A |
| Separate `Say Ok`, 35919 input | 35840 cached / 140 pages | coherent short `Ok` | 46432.0 effective tok/s | 0.77s | 17.8 tok/s |

The failed request was Gallama request `a5fd0b6a`, with a 148940-byte Anthropic
request body, temperature 0.7, streaming enabled, and max output 16384. It did
not reach final generation statistics because the user disconnected after the
visible degeneration.

## Overlapping-request confound

While `a5fd0b6a` was still streaming, request `8a681b7a` (`Say Ok`) was routed to
the same worker port. The outer manager logged one active request for port 8001
but still selected it. The bad request disconnected immediately before the
short request completed.

This matters because GLM's sparse implementation maintains sequence-dependent
state on MLA/indexer module instances. Examples include cached indexer/top-k
selection and graph/static buffers. Even if the async generator serializes some
forward work, request start, cancellation, cache preparation, or sequence reset
may mutate state shared with the streaming job.

It is not yet proven that overlap caused this failure. The model was already
producing visibly bad content when the user chose to abort; exact token-level
timing relative to the second request was not captured. Nevertheless, a clean
single-client rerun is required before attributing the failure solely to
partial-page reuse.

## What is proven

- The failure is real model output stored in structured Pi reasoning/text.
- It can recur while both Gallama health endpoints remain healthy.
- It occurs on a clean conversation branch that excludes the original garbage.
- The production profile has partial prompt caching enabled by default.
- This contradicts an earlier validated GLM serving requirement.
- A second request was routed to the same worker during the failed stream.
- The quant can also generate coherent output at the same approximate context.
- No CUDA, OOM, placement, or health error accompanies the degeneration.

## What is not yet proven

- Whether disabling partial-page reuse alone fixes this exact 35.8k turn.
- Whether the overlapping request was necessary or sufficient for corruption.
- Whether temperature 0.7 exposes a marginal-logit issue that greedy decoding
  would hide.
- Whether full-page reuse itself is safe for this newer sparse/pipeline stack at
  35k+, despite passing the older controlled correctness test.
- Whether corruption originates during cached tail prefill, the first sparse
  decode token, or later decode after request-state mutation.
- Whether the issue is specific to GLM's auxiliary DSA/indexer state or to a
  more general partial K/V-page copy invariant.

## Proposed decisive validation

Do not run a broad sweep. Use one controlled reproduction with the production
stack:

1. Add only these production profile settings:

   ```yaml
   use_prompt_cache: true
   use_partial_prompt_cache: false
   ```

2. Restart Gallama in `exl_glm`, inside tmux with persistent verbose logs.
3. Ensure no other Pi, curl, health-content probe, or test agent submits model
   requests during the reproduction. Ordinary `/health` GETs are acceptable.
4. Start from the clean Pi branch immediately before the coherent `thanks`
   turn.
5. Send the exact failed substantive prompt.
6. Let at least 256 output tokens complete unless the output is clearly
   degenerate; retain the body even on failure.
7. Send a second nontrivial follow-up to test request reuse.
8. Record prompt tokens, full-page `cache_tok/cache_pg`, TTFT, prefill and decode
   throughput, response text symptoms, stop reason, and whether any partial-copy
   instrumentation fired.

Expected behavior if partial reuse is the primary cause:

- Full-page cache hit remains about 35584 tokens.
- At most 255 tail tokens are recomputed.
- Both substantive turns remain coherent.
- No repeated reasoning tags or numeric/list collapse appears.

If failure remains, the next single A/B should disable all prompt cache for the
same prompt. Only after that should sampling or sparse-kernel variants be
changed.

## Potential implementation fixes

### Minimal production safeguard

Set `use_partial_prompt_cache: false` in every GLM serving profile. Consider
making Gallama default this to false automatically for `glm_moe_dsa` models so
future profiles cannot silently regress.

### Correct partial-page reuse

If partial reuse is important enough to repair, identify every GLM state item
that must accompany or be reconstructed after a partial K/V copy. Possible
requirements include:

- copied latent-cache/indexer rows and positions,
- DSA key/indexer cache length metadata,
- cached top-k/gather selections,
- graph/static buffers tied to sequence identity or length,
- a forced per-sequence reset followed by deterministic recomputation of the
  unmatched partial page.

A narrow internal invariant test should compare partial-copy state with a clean
recompute of the same prefix before relying on final logits.

### Enforce single-request routing

Gallama should not route another generation to an instance whose streaming
response is still active when `max_concurrent_requests=1`. The active count must
cover the full streamed body lifetime, not only the time until HTTP headers or
the streaming response object is returned. Cancellation cleanup should finish
before the instance becomes selectable again.

## Questions for expert review

1. Does ExLlamaV3's partial-page copier copy every cache layer/state required by
   GLM MLA+DSA, or only standard paged K/V/latent tensors?
2. Which GLM module fields are sequence-specific but currently stored globally
   on the module instance?
3. Can `prepare_prefill()` safely partial-copy a GLM page if the unmatched tail
   is recomputed, or should partial reuse be categorically disabled for this
   architecture?
4. Is the full-page content hash sufficient for all GLM sparse/indexer state,
   or must the hash/reference include auxiliary state too?
5. Can a second `AsyncJob` reset `_glm_begin_sequence()` or indexer graph state
   while another job is decoding?
6. Does Gallama release its per-instance active slot too early for streamed
   Anthropic responses?
7. What instrumentation would most directly localize the first divergence:
   cached-prefix hidden-state comparison, indexer top-k parity, first-token
   logits, or per-layer export around the partial-page boundary?
8. Should Gallama hard-code safe defaults by detected architecture rather than
   relying on every model profile to remember this exception?

## Evidence locations

- Latest failed Pi session:
  `/home/remichu/.pi/agent/sessions/--home-remichu--/2026-07-11T10-18-21-986Z_019f50af-6da2-7299-a2e3-b39494676f47.jsonl`
  (failed prompt/response at lines 125-126)
- Verbose server log:
  `/home/remichu/logs/glm52-3bpw-repro-exlglm-launch-20260711.log`
- Production Gallama config:
  `/home/remichu/gallama/model_config.yaml` (`glm-5.2` begins near line 191)
- Gallama cache-switch defaults:
  `/home/remichu/work/ML/gallama/src/gallama/backend/llm/engine/exllamav3/exllamav3.py`
- ExLlamaV3 partial-page path:
  `exllamav3/generator/job.py`
- Full experiment history and current correction:
  `GLM/experiment_result.md`, entries beginning near lines 8237, 17779, and
  17903

## Current repository state

- GLM repository branch: `glm5.2-mtp-allocator-fix`
- Diagnostic record commits:
  - `9aa230a` — initial healthy-server reproduction
  - `c5037f0` — recurring failure, partial-cache regression, and overlap confound
- No production prompt-cache configuration change or serving restart was made
  as part of writing this brief.
