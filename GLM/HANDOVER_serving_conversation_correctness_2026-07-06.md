# Handover — GLM serving/conversation correctness, prefill-first

**Date:** 2026-07-06 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Scope:** GLM-5.2 serving quality under real Pi/gallama conversations. Leave MTP aside.

## TL;DR

The user reports that GLM-5.2 performs badly in real use. Treat that as the
primary correctness signal now. Do **not** resume MTP until normal serving and
prefill behavior are trusted.

The current strongest suspicion is not the MTP draft head. It is either:

1. serving config drift after the completed-rig GPU ordinal change, or
2. prefill / request-state correctness under gallama, especially sparse b12x +
   DSA indexer state across real chat requests.

Use a real Pi conversation through gallama as the final measuring stick. A short
benchmark `gen:` line is not enough.

## Important current context

`~/gallama/model_config.yaml` currently has GLM entries that still use the old
5-GPU mask:

```text
CUDA_VISIBLE_DEVICES=0,3,4,1,2
```

On the completed rig, the validated 5-GPU role order is:

```text
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1
logical cuda 0/1/2/3/4 = RTX PRO 6000, RTX PRO 6000, RTX 5090, RTX 4090, RTX 3090
```

The validated completed-rig sparse baseline also requires:

```text
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2
```

Without targeted staging, the completed rig previously showed hidden-state and
DSA top-k corruption across logical cuda `1 -> 2`, causing degenerate output.
Therefore, before debugging model math, first make sure the serving config uses
the corrected GPU mask and bad-peer workaround.

There is also an older serving warning in `GLM/HANDOVER_b12x_serving_fix.md`:
single-sequence benchmark paths using b12x/idx graphs may not be serving-safe
unless per-request indexer/graph state is reset correctly. This remains relevant
because gallama reuses one model object across requests.

## Success criteria

A configuration is not "correct" just because it loads or answers "hello".

A candidate passes only if all of these hold:

- gallama serves multiple independent requests without CUDA errors
- a forked Pi session using provider `gallama` can answer normal conversation
  prompts coherently
- multi-turn memory inside the same Pi session works
- the model obeys facts given in the prompt instead of drifting into generic or
  repetitive text
- output is non-degenerate: no repeated `!`, repeated newlines, NULs, token loops,
  or obvious chat-template collapse

Record the actual prompts and responses. This is the ultimate quality gate.

## Investigation plan

### 1. Make a test gallama profile, do not overwrite the working one first

Back up the current config:

```bash
cp ~/gallama/model_config.yaml ~/gallama/model_config.yaml.bak-glm-correctness-20260706
```

Create a temporary model entry, for example `glm-5.2-correctness-16k`, by copying
the current `glm-5.2` entry and changing only what is needed for correctness
testing.

Minimum required changes:

```yaml
env:
  CUDA_DEVICE_ORDER: PCI_BUS_ID
  CUDA_VISIBLE_DEVICES: "0,6,7,2,1"
  GLM_BAD_P2P_CPU_BOUNCE_PAIRS: "1:2"
```

Avoid alias ambiguity while testing. The current config has multiple GLM entries
with `local` / `local-chat` aliases. For Pi testing, make the test profile the
only active `local` alias, or add a temporary Pi model id pointing to the exact
gallama model you want to test.

### 2. Start with a dense latent serving baseline

First prove the full model and chat stack are sane without sparse prefill.

Temporary dense env:

```yaml
GLM_MLA_MODE: latent
GLM_MLA_ABSORBED: "0"
EXLLAMAV3_MINIMAX_M3_SPARSE_ATTENTION: unset
```

Do **not** set these for the dense baseline:

```text
GLM_MLA_B12X_LATENT
GLM_MLA_B12X_EXTEND
GLM_DSA_SPARSE
GLM_B12X_DECODE_GRAPH
GLM_IDX_DECODE_GRAPH
GLM_IDX_SCORE_KERNEL
GLM_IDX_SCORE_GRAPH
GLM_DSA_PREFILL_GATHER
GLM_PREFILL_PIPELINE
```

If dense latent fails real Pi conversation, the issue is broader than sparse
prefill. Then inspect chat template, gallama request encoding, quant quality, and
basic ExLlamaV3 GLM forward behavior before touching sparse code.

If dense latent passes, move to sparse serving tests.

### 3. Sparse prefill serving test, graph-off first

Next enable sparse/b12x prefill but keep graph paths conservative:

```yaml
GLM_MLA_MODE: latent
GLM_MLA_B12X_LATENT: "1"
GLM_MLA_B12X_EXTEND: "1"
GLM_DSA_SPARSE: "1"
GLM_MLA_ABSORBED: "0"
GLM_DSA_GATHER: "1"
GLM_DSA_GATHER_MIN_CTX: "32768"
GLM_MLA_DECODE_EINSUM_FP16: "1"
GLM_DSA_PREFILL_GATHER: "1"
GLM_IDX_PREFILL_QUERY_TILE: "512"
GLM_IDX_PREFILL_KEY_TILE: "8192"
GLM_MLA_LATENT_QSUB: "16"
EXL3_GEMV_BSZ1: "1"
GLM_DSA_GATHER_CACHE: "0"
GLM_PREFILL_PIPELINE: "1"
GLM_PREFILL_PIPELINE_GRAPH: "0"
GLM_B12X_DECODE_GRAPH: "0"
GLM_IDX_DECODE_GRAPH: "0"
GLM_IDX_SCORE_GRAPH: "0"
```

Only after this passes real Pi conversation should decode/indexer graphs be
reintroduced one at a time.

### 4. Launch gallama in tmux and log everything

Use the existing gallama run path and keep port `8000` if Pi's `gallama`
provider is pointed there. If port `8000` is already occupied by another model,
stop that server or temporarily update Pi's provider base URL.

```bash
mkdir -p /home/remichu/logs
tmux new-session -d -s gallama-glm52-correctness 'cd /home/remichu/work/ML/gallama && \
PYTHONPATH=/home/remichu/work/ML/gallama/src \
/home/remichu/miniconda3/envs/exl_glm/bin/python -m gallama.cli run glm-5.2-correctness-16k \
  --host 127.0.0.1 --port 8000 \
  --log-file /home/remichu/logs/gallama-glm52-correctness-app.log \
2>&1 | tee /home/remichu/logs/gallama-glm52-correctness-launch.log'
```

Check readiness:

```bash
curl -fsS http://127.0.0.1:8000/health
```

If healthcheck endpoint is unavailable, use a tiny chat request instead.

### 5. Smoke exact gallama endpoint before Pi

Use both OpenAI-compatible and Anthropic-compatible endpoints if gallama exposes
both. Pi's configured `gallama` provider uses Anthropic messages at
`http://localhost:8000`.

OpenAI-style smoke:

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm-5.2-correctness-16k","messages":[{"role":"user","content":"Answer in one sentence: what is 17+25?"}],"max_tokens":64,"temperature":0}'
```

Anthropic-style smoke:

```bash
curl -sS http://127.0.0.1:8000/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'x-api-key: gallama' \
  -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"glm-5.2-correctness-16k","max_tokens":128,"temperature":0,"messages":[{"role":"user","content":"Answer in one sentence: what is 17+25?"}]}'
```

Then send at least two independent requests in a row. If request 1 is good and
request 2 degrades or crashes, suspect request-state reset, not prompt quality.

### 6. Pi conversation gate

Pi provider config currently has:

```text
provider: gallama
baseUrl: http://localhost:8000
model id: local
```

If the gallama test profile is aliased as `local`, run:

```bash
pi -p --provider gallama --model local --session-id glm52-correctness-smoke \
  "Remember this code word: vermilion. Reply only with 'stored'."

pi -p --provider gallama --model local --session-id glm52-correctness-smoke \
  "What code word did I ask you to remember? Also answer: what is 17+25?"
```

For the real measuring stick, fork an existing Pi session that represents how
the user actually works:

```bash
pi --provider gallama --model local --fork <existing-session-id> \
  --name glm52-correctness-realchat
```

Then ask normal task questions from that session. Do not use only artificial
short prompts. Capture the transcript or at least paste representative bad/good
responses into `GLM/experiment_result.md`.

Good prompts for the first pass:

```text
In this session, summarize what I was trying to achieve in three bullets.
```

```text
Use only these facts: Mira has 3 blue keys, Bao has 5 red keys, and Lin has 2
green keys. Who has the most keys, and how many more than Lin?
```

```text
Trả lời bằng tiếng Việt ngắn gọn: nếu tôi nói "prefill bị sai", bước kiểm tra
đầu tiên nên là gì?
```

Failure symptoms to record:

- cannot remember the previous user message in the same session
- answers a different question than asked
- generic rambling instead of using provided facts
- repeats a phrase/token
- produces obvious template/control text
- good first request but bad second request

## If conversation fails: isolate prefill correctness

Do not jump directly into kernel optimization. Add or run a focused probe that
uses the same chat-formatted prompt and compares these cases:

1. full prompt prefill in one chunk
2. same prompt chunked at `max_chunk=512`
3. same prompt chunked at `max_chunk=2048`
4. prefix prefill + suffix extend, with suffix lengths `1, 2, 4, 8`
5. two independent requests through one reused model object

Compare:

- final logits top-k
- greedy next token
- generated continuation for 32-64 tokens
- per-layer DSA `_glm_idx_kcache_len` at chunk boundaries
- whether `_glm_idx_cached_topk`, `_glm_gather_cached_topk`, and b12x graph
  state are cleared at request start

The known MTP verifier issue is specifically `seqlen=2` target-window extend
after an existing cache. This new probe should answer whether normal serving
also hits a bad multi-token extend/prefill path, or whether the failure is
request-state/chat-template specific.

## Bisect order after dense passes

Use one change at a time, and re-run the same Pi/curl prompts:

1. corrected GPU mask + bad-peer bounce, dense latent only
2. sparse prefill graph-off, decode/indexer graphs off
3. enable `GLM_IDX_SCORE_KERNEL=1`
4. enable `GLM_IDX_SCORE_GRAPH=1`
5. enable `GLM_IDX_DECODE_GRAPH=1`
6. enable `GLM_B12X_DECODE_GRAPH=1`
7. enable `GLM_PREFILL_PIPELINE_GRAPH=1` only for 16k-specific testing

If a step causes first-request-good / second-request-bad behavior, inspect
per-request reset of the state introduced by that step.

## Logging requirement

After every serving test, update `GLM/experiment_result.md` with:

- exact gallama model entry or config diff
- tmux session and log paths
- Pi command/session id or curl request summary
- GPU mask and logical-to-physical map
- model path, placement YAML, `--tensor_p`, cache size, max sequence length,
  max chunk size
- all GLM env flags
- prompt length if available
- representative responses
- pass/fail conclusion and next action

Do not promote a serving config based only on benchmark throughput. The pass
condition is real conversation quality through Pi/gallama.

