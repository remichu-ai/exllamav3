# Handover - GLM MTP verifier/cache identity is the next blocker

**Date:** 2026-07-07 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Latest commits:**

```text
7a4d112 Add GLM MTP retest switches
9e2d487 Mitigate GLM indexer small-row MTP drift
14b0998 Add GLM MTP indexer EXL3 handover
82a4a30 Log GEMV-disabled MTP check
0edd7dd Trace GLM MTP blocker to indexer GEMV
```

## TL;DR

MTP is still required, but **do not enable active MTP in production yet**.

The previous allocator/indexer blocker is fixed enough for normal generation:

```bash
GLM_IDX_RECONSTRUCT=wq_b
```

This must remain in the MTP debug environment. It forces GLM DSA indexer `wq_b` through reconstruct/HGEMM instead of allocator-sensitive packed EXL3 small-row execution, and it is now honored by both:

- eager `_glm_indexer_forward(...)`
- decode-graph `_glm_indexer_decode_graphed(...)`

Normal 16k generation with this flag is quality-gated and fast:

```text
prefill 1399.5 tok/s, TTFT 11.707s, decode 27.29 tok/s, unique=41 coherent
log: GLM/logs/glm_bench_16k_idx_reconstruct_wqb_decodegraphfix_20260707.log
```

But **MTP verifier/cache sequencing still diverges**. The next session should focus only on proving/fixing target verifier identity before trying to tune MTP speed or acceptance rate.

## Current MTP status

Safe / fixed:

- MTP component loads.
- Target allocator/indexer corruption from draft-cache timing is fixed with `GLM_IDX_RECONSTRUCT=wq_b`.
- Normal GLM generation with the flag is production candidate.

Still unsafe:

- Active MTP speculative decoding.
- Draft-only verifier path.
- Any MTP speed or acceptance-rate number.

Keep this cap/guard for production until verifier identity passes:

```python
mtp_force_reject=True
```

## What was just tested

### 1. Guarded draft-only verifier, 1 draft token

Log:

```text
GLM/logs/glm_mtp_draftverify_wqb_20260707.log
```

Command shape:

```bash
GLM_IDX_RECONSTRUCT=wq_b GLM_MTP_DEBUG=1 \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 \
GLM_MLA_DECODE_EINSUM_FP16=1 GLM_DSA_PREFILL_GATHER=1 \
GLM_IDX_PREFILL_QUERY_TILE=512 GLM_IDX_PREFILL_KEY_TILE=8192 \
GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 GLM_F9_NONSM120_TF32=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_mtp_spec_decode.py \
  --tensor_p --max_new_tokens 16 --num_draft_tokens 1 --max_chunk 512 \
  --draft_only_verify
```

Result:

```text
Starts clean: 334, 61789, 7036, 25
Then diverges.
baseline_full=[334, 61789, 7036, 25, 73897, 2090, 315, 10951, 22105, 3714, 3700, 1212, 13523, 9310]
mtp_full     =[334, 61789, 7036, 25, 10951, 22105, 3714, 3700, 323, 13523, 9310, 11696, 88056, 55798]
```

Reported `accepted=7 rejected=0 acc_rate=1.000`, but this acceptance result is invalid because output is not token-identical to baseline.

### 2. Guarded draft-only verifier, 2 draft tokens

Log:

```text
GLM/logs/glm_mtp_draftverify2_wqb_20260707.log
```

Result:

```text
Diverges immediately after token 0.
baseline next token: 61789
verifier/MTP token : 1972
baseline_full=[334, 61789, 7036, 25, 73897, 2090, 315, 10951, 22105, 3714, 3700, 1212, 13523]
mtp_full     =[334, 1972, 66475, 10951, 22105, 46826, 320, 8326, 4900, 8, 14168, 973, 444]
```

This means the verifier/cache path itself is not equivalent to sequential target decode.

### 3. Forced active MTP, 1 draft token, deferred draft cache

Log:

```text
GLM/logs/glm_mtp_active1_wqb_defercache_20260707.log
```

Command added `--active_mtp --defer_draft_cache_alloc`.

Result:

```text
Crash in target/MTP prefill path:
TypeError: 'NoneType' object does not support item assignment
exllamav3/modules/mla.py:_latent_write_paged(...)
k_cache[page, tok_off:tok_off + chunk, 0, :] = latent_new[q:q + chunk]
```

Interpretation: active MTP/cache setup is still not wired correctly when draft cache allocation is deferred. Do not chase speed here until verifier identity is fixed.

### 4. Forced active MTP without deferred cache

Log:

```text
GLM/logs/glm_mtp_active1_wqb_20260707.log
```

This run showed the old allocator-order symptom in the baseline (`334 -> 3851`) because the draft cache was allocated before target prefix. Treat it as an invalid MTP correctness run. Active MTP must avoid the bad allocator order, use the `wq_b` fallback everywhere, or explicitly clear allocator state before target prefix.

## Probe changes now available

`GLM/probe_mtp_spec_decode.py` has new switches:

```text
--draft_only_verify        use GLM_MTP_DRAFT_ONLY_VERIFY=1 path while keeping mtp_force_reject guard
--active_mtp              temporarily set draft_model.caps["mtp_force_reject"] = False for forced active testing
--defer_draft_cache_alloc allocate draft cache after target and draft model load
```

Use these only for debugging. Production still keeps `mtp_force_reject=True`.

## Exact runtime context

Model:

```text
/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0
```

Placement:

```text
GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
--tensor_p
--reserve 16,16,5,2,2
```

Prompt/cache for these MTP probes:

```text
prompt toks: 29
cache toks : 512
max_chunk  : 512
max_new    : 16
```

Base env:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768
GLM_MLA_DECODE_EINSUM_FP16=1 GLM_DSA_PREFILL_GATHER=1
GLM_IDX_PREFILL_QUERY_TILE=512 GLM_IDX_PREFILL_KEY_TILE=8192
GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1
GLM_F9_NONSM120_TF32=1
GLM_IDX_RECONSTRUCT=wq_b
```

## The next debugging target

The next bug is probably **not** draft model quality. It is that the target verifier/cache path does not reproduce sequential target decode.

Build a new focused probe:

```text
GLM/probe_mtp_target_verifier_identity.py
```

Goal: with no active draft model first, prove that verifier-style target forward equals ordinary sequential target decode for the same prompt and token sequence.

### Required test shape

1. Load target only using the same placement/env.
2. Prefill prompt into target cache.
3. Record baseline sequential greedy tokens for e.g. 8-16 steps:

```text
T0=334, T1=61789, T2=7036, T3=25, ...
```

4. Reset/reload target in the same process or use two isolated target instances if memory permits.
5. Replay the same prefix, then run verifier-style single-token forwards with the same params used by MTP verifier:

```python
params = {
    "attn_mode": "flash_attn",
    "block_table": block_index,
    "cache": target_cache,
    "cache_seqlens": cache_seqlens,
    "glm_target_verify": True,
    "glm_target_verify_num_tokens": 1,
}
params.update(draft_model.draft_verifier_params)  # only after target-only baseline is understood
```

6. Compare after every step:

- input token ID
- `cache_seqlens`
- `seq.kv_position`
- generated greedy token
- top-k IDs if token differs
- logit max/mean diff if comparing two target instances
- per-MLA `_glm_idx_kcache_len`
- whether `_glm_idx_cached_topk` / gather cache exists
- page positions for first few cache pages

### Expected invariant

For every step:

```text
sequential target next token == verifier-style target next token
```

If this invariant fails, MTP must stay disabled.

## Likely suspects, in order

1. **`cache_seqlens` off by one** in verifier path.
   - In `iterate_mtp_draft_only_verify_gen`, cache_seqlens is set from `seq.kv_position` before calling target forward.
   - Confirm whether target forward expects previous length or current write position after `job.receive_sample` has advanced the sequence.

2. **Verifier input token mismatch.**
   - In the draft-only verifier, first accepted current token is checked against draft token, then verifier forwards `batch_ids = job.get_input_ids_list(add_to_cache=True)`.
   - Confirm this returns exactly the token that should be verified next, not the just-accepted current token or an already-advanced token.

3. **DSA side-cache state not aligned with paged KV.**
   - Inspect every MLA module:
     - `_glm_idx_kcache_len`
     - `_glm_idx_cached_topk`
     - DSA gather cache fields
   - `rewind_mtp_draft_model(draft_len - 1)` currently rewinds the **draft model**, not necessarily all target-side verifier state.

4. **`glm_target_verify` path changes attention behavior.**
   - Compare normal single-token target forward with and without:
     - `glm_target_verify=True`
     - `glm_target_verify_num_tokens=1`
     - `draft_model.draft_verifier_params`

5. **Exported target hidden alignment.**
   - `job.mtp_last_hidden` is used as MTP target hidden input for subsequent draft tokens.
   - Check whether it corresponds to the accepted token position or the next token position.

6. **Graph path masking issue.**
   - If identity fails with graphs on, rerun the same identity probe with:

```bash
GLM_B12X_DECODE_GRAPH=0 GLM_IDX_DECODE_GRAPH=0 GLM_IDX_SCORE_GRAPH=0
GLM_PREFILL_PIPELINE=0 GLM_PREFILL_PIPELINE_GRAPH=0
```

If graph-off fixes identity, narrow graph capture/static buffer assumptions. If graph-off still fails, focus on cache/position params.

## Suggested first run in next session

Run a **target-only** identity probe before touching MTP draft acceptance:

```bash
# New script to create first:
GLM_IDX_RECONSTRUCT=wq_b GLM_MTP_DEBUG=1 \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 \
GLM_MLA_DECODE_EINSUM_FP16=1 GLM_DSA_PREFILL_GATHER=1 \
GLM_IDX_PREFILL_QUERY_TILE=512 GLM_IDX_PREFILL_KEY_TILE=8192 \
GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 \
GLM_F9_NONSM120_TF32=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_mtp_target_verifier_identity.py \
  --tensor_p --max_new_tokens 8 --max_chunk 512
```

Run in tmux and log output. If the identity probe fails, log the exact first failing step and inspect the suspects above.

## Do not repeat yet

- Do not benchmark MTP speed.
- Do not tune acceptance rate.
- Do not run 16k MTP benchmark.
- Do not disable `GLM_IDX_RECONSTRUCT=wq_b` while debugging MTP.
- Do not treat `accepted=` counters as meaningful until token identity passes.
- Do not use active MTP without controlling draft-cache allocation timing; allocating draft cache before target prefix can still taint the baseline if the fallback is incomplete.

## Success criteria to promote MTP later

Only after all of these pass:

1. Target-only verifier identity passes for 8-16 tokens.
2. Draft-only verifier with `num_draft_tokens=1` is token-identical to baseline.
3. Draft-only verifier with `num_draft_tokens=2` is token-identical to baseline.
4. Forced active MTP with `num_draft_tokens=1` is token-identical to baseline.
5. Forced active MTP with `num_draft_tokens=2` is token-identical to baseline.
6. 16k quality-gated run passes with coherent generation and logs both prefill and decode.
7. Only then record acceptance rate and speedup as meaningful.
