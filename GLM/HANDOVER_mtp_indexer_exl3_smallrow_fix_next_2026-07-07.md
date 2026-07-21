# Handover - GLM MTP allocator blocker traced to packed EXL3 small-row indexer projections

**Date:** 2026-07-07 +08  
**Repo/worktree:** `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`  
**Branch:** `glm5.2-phase1`  
**Related commits:**

```text
82a4a30 Log GEMV-disabled MTP check
0edd7dd Trace GLM MTP blocker to indexer GEMV
d790ba3 Narrow GLM MTP draft cache allocator probe
aa3b597 Add GLM MTP draft cache blocker handover
426a37a Document GLM MTP draft cache blocker
```

## TL;DR for next session

The GLM MTP blocker is now traced to **allocator-sensitive packed EXL3 small-row execution in GLM DSA indexer projections**, specifically indexer `wq_b` / `wk` inside `_glm_indexer_forward`.

Do **not** spend the next session on MTP verifier logic, lm_head, argmax, draft hidden states, acceptance rate, CUDA graphs, or draft-cache live tensor allocation. Those were already ruled out or narrowed away.

The clean mitigation found so far is:

```bash
GLM_IDX_RECONSTRUCT=wq_b
# or
GLM_IDX_RECONSTRUCT=wk
```

Both force a selected GLM indexer projection through full reconstruct/HGEMM instead of packed EXL3 small-row execution, and both clean the target token flip.

Important correction: this is **not GEMV-only**. Disabling our custom `ext.exl3_gemv` path with `EXL3_GEMV_BSZ1=0` still fails. The problem is broader than that one custom kernel: packed EXL3 small-row indexer projections are allocator-sensitive; full reconstruct/HGEMM is clean.

## Current best problem statement

Observed bad boundary:

```text
Clean target baseline: 334 -> 61789
Bad deferred-draft-cache setup: can become 14364 -> 26582, 21989 -> 279, or 334 -> 3851 depending on allocator/code path
```

The trigger remains draft-cache construction timing before target prefix:

```text
MTP constructed, no draft cache        -> clean
MTP loaded, no draft cache             -> clean
MTP loaded, draft cache after token0   -> clean
MTP loaded, draft cache before prefix  -> bad unless mitigated
```

But the draft cache itself has no live KV tensors in the narrowed failing timing:

```text
[draft cache after model load] tensors=0 bytes=0 mib=0.00 devices=[]
[target cache after load] tensors=156 bytes=92012544 mib=87.75 devices=['cuda:0', 'cuda:1', 'cuda:2', 'cuda:3', 'cuda:4']
```

So the draft-cache construction changes CUDA allocator/free-block state; target prefix then consumes allocator-sensitive packed EXL3 small-row outputs in the GLM DSA indexer path.

## Files changed by the investigation

### `GLM/probe_mtp_cache_mutation.py`

Diagnostic additions:

- `--single_prefix_branch` / related branch-control flags from earlier work.
- cache storage summaries.
- allocator probes:
  - `--empty_cache_after_draft_load`
  - `--empty_cache_after_draft_cache`
  - `--sync_after_draft_load`
  - `--sync_after_draft_cache`
  - `--dummy_cuda_alloc_mib`
  - `--dummy_cuda_alloc_devices`
- trace/zero probes:
  - `--trace_prefix_modules`
  - `--zero_cuda_empty_prefix`
  - `--zero_cuda_empty_filter`

### `exllamav3/modules/mla.py`

Diagnostic env added inside `_glm_indexer_forward`:

```bash
GLM_IDX_RECONSTRUCT=wq_b
GLM_IDX_RECONSTRUCT=wk
GLM_IDX_RECONSTRUCT=weights_proj
GLM_IDX_RECONSTRUCT=all
```

This env wraps selected indexer projection calls and forces `params['reconstruct'] = True` only for that projection.

The intended probe semantics:

```text
wq_b          -> indexer query projection from q_resid
wk            -> indexer key projection from hidden state
weights_proj  -> indexer per-head score weights projection
all           -> all three indexer projections
```

## Critical logs and outcomes

### 1. Graphs are not the primary cause

Log:

```text
GLM/logs/glm_mtp_graph_off_badcase_20260707.log
```

Command shape:

```bash
GLM_B12X_DECODE_GRAPH=0 GLM_IDX_DECODE_GRAPH=0 GLM_IDX_SCORE_GRAPH=0 \
GLM_PREFILL_PIPELINE=0 GLM_PREFILL_PIPELINE_GRAPH=0 \
python -u GLM/probe_mtp_cache_mutation.py \
  --tensor_p --max_chunk 512 --setup_stage load \
  --target_blind_to_draft --defer_draft_cache_alloc \
  --single_prefix_branch
```

Result:

```text
token0=14364 token1=26582
```

Conclusion: disabling graphs/pipeline does not clean the case.

### 2. `empty_cache()` after draft-cache construction cleans, but sync does not

Logs:

```text
GLM/logs/glm_mtp_empty_cache_after_dcache_20260707.log
GLM/logs/glm_mtp_empty_cache_after_dcache_graphon_20260707.log
GLM/logs/glm_mtp_sync_after_dcache_20260707.log
GLM/logs/glm_mtp_empty_cache_after_draft_load_20260707.log
```

Results:

```text
empty_cache() after Cache(draft_model, ...) graph-off -> clean 334 -> 61789
empty_cache() after Cache(draft_model, ...) graph-on  -> clean 334 -> 61789
synchronize() after Cache(draft_model, ...)           -> bad   14364 -> 26582
empty_cache() after draft_model.load() only           -> bad   21989 -> 279
```

Conclusion: this is allocator/free-block-state sensitive, not synchronization alone.

### 3. Generic retained allocation is not enough

Log:

```text
GLM/logs/glm_mtp_dummy88_nodcache_20260707.log
```

Command shape:

```bash
python -u GLM/probe_mtp_cache_mutation.py \
  --tensor_p --max_chunk 512 --setup_stage load \
  --target_blind_to_draft --skip_unused_draft_cache \
  --defer_draft_cache_alloc \
  --dummy_cuda_alloc_mib 88 --dummy_cuda_alloc_devices cuda:0 \
  --single_prefix_branch
```

Result:

```text
clean 334 -> 61789
```

Conclusion: generic live memory pressure does not reproduce the flip. The important condition is stale/free-block contents or allocation pattern, not simply using ~88 MiB.

### 4. MLA/indexer zeroing narrowed the target

Logs:

```text
GLM/logs/glm_mtp_zero_empty_mla_badcase_20260707.log
GLM/logs/glm_mtp_zero_empty_idxstream_badcase_20260707.log
GLM/logs/glm_mtp_zero_empty_indexer_forward_badcase_20260707.log
GLM/logs/glm_mtp_zero_empty_indexer_forward_sites_20260707.log
```

Results:

```text
Zero all CUDA torch.empty/empty_like whose stack includes exllamav3/modules/mla.py:
  clean 334 -> 61789

Zero only _glm_indexer_prefill_topk_streamed:
  bad 21989 -> 279

Zero all CUDA torch.empty/empty_like whose stack includes _glm_indexer_forward:
  clean 334 -> 61789
```

Zero-site report for `_glm_indexer_forward`:

```text
63x exllamav3/modules/quant/exl3.py:126:forward:empty
21x exllamav3/modules/mla.py:2465:_glm_indexer_prefill_topk_streamed:empty
```

Since top-k-streamed alone did not clean, the decisive area is the EXL3 packed projection outputs allocated from `exllamav3/modules/quant/exl3.py:126` while called from `_glm_indexer_forward`.

### 5. Per-indexer reconstruct matrix

Log:

```text
GLM/logs/glm_mtp_idx_reconstruct_matrix_20260707.log
```

Command shape:

```bash
for tag in wq_b wk weights_proj all; do
  GLM_IDX_RECONSTRUCT=$tag python -u GLM/probe_mtp_cache_mutation.py \
    --tensor_p --max_chunk 512 --setup_stage load \
    --target_blind_to_draft --defer_draft_cache_alloc \
    --single_prefix_branch
done
```

Results:

```text
GLM_IDX_RECONSTRUCT=wq_b          -> clean 334 -> 61789
GLM_IDX_RECONSTRUCT=wk            -> clean 334 -> 61789
GLM_IDX_RECONSTRUCT=weights_proj  -> partial: token0=334, token1=3851
GLM_IDX_RECONSTRUCT=all           -> clean 334 -> 61789
```

Conclusion: the sensitive projections are `wq_b` and/or `wk`. `weights_proj` is not sufficient.

### 6. Graph-on confirmation for the narrow mitigation

Log:

```text
GLM/logs/glm_mtp_idx_reconstruct_wqb_graphon_20260707.log
```

Command shape:

```bash
GLM_IDX_RECONSTRUCT=wq_b \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 \
python -u GLM/probe_mtp_cache_mutation.py \
  --tensor_p --max_chunk 512 --setup_stage load \
  --target_blind_to_draft --defer_draft_cache_alloc \
  --single_prefix_branch
```

Result:

```text
clean 334 -> 61789
```

Conclusion: `GLM_IDX_RECONSTRUCT=wq_b` is not just a graph-off artifact.

### 7. GEMV-disabled check requested by user

Log:

```text
GLM/logs/glm_mtp_disable_gemv_badcase_20260707.log
```

Command shape:

```bash
EXL3_GEMV_BSZ1=0 python -u GLM/probe_mtp_cache_mutation.py \
  --tensor_p --max_chunk 512 --setup_stage load \
  --target_blind_to_draft --defer_draft_cache_alloc \
  --single_prefix_branch
```

Result:

```text
bad 14364 -> 26582
```

Conclusion: custom `ext.exl3_gemv` is not the whole problem. With `EXL3_GEMV_BSZ1=0`, `EXL3QuantLinear.forward()` takes the packed `bc.run_alloc(...)` small-row path and the allocator sensitivity remains. Use wording: **packed EXL3 small-row indexer projections**, not GEMV-only.

## Runtime/env used by these probes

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

Prompt/cache:

```text
prompt toks: 29
cache toks : 512
max_chunk  : 512
```

Base env:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0
GLM_IDX_SCORE_KERNEL=1
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768
GLM_MLA_DECODE_EINSUM_FP16=1 GLM_DSA_PREFILL_GATHER=1
GLM_IDX_PREFILL_QUERY_TILE=512 GLM_IDX_PREFILL_KEY_TILE=8192
GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1
GLM_F9_NONSM120_TF32=1
```

Most diagnosis used graph/pipeline off for repeatability:

```bash
GLM_B12X_DECODE_GRAPH=0 GLM_IDX_DECODE_GRAPH=0 GLM_IDX_SCORE_GRAPH=0
GLM_PREFILL_PIPELINE=0 GLM_PREFILL_PIPELINE_GRAPH=0
```

Graph-on confirmation used:

```bash
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 GLM_IDX_SCORE_GRAPH=1
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1
```

## Code areas to inspect next

### `exllamav3/modules/quant/exl3.py`

Relevant code today:

```python
if not reconstruct:
    rows = x.numel() // x.shape[-1]
    if rows <= AUTO_RECONSTRUCT_THRESHOLD:
        if rows == 1 and os.environ.get("EXL3_GEMV_BSZ1", "0") != "0":
            dtype = out_dtype or self.default_out_dtype
            shape = x.shape
            out_shape = shape[:-1] + (self.out_features,)
            x_flat = x.view(rows, self.in_features)
            y = torch.empty(out_shape, dtype = dtype, device = x.device)
            y_flat = y.view(rows, self.out_features)
            ext.exl3_gemv(...)
            if self.bias is not None:
                y += self.bias
            return y
        dtype = out_dtype or self.default_out_dtype
        return self.bc.run_alloc(x, self.out_features, dtype == torch.float)
return self.reconstruct_hgemm(x, out_dtype)
```

The failing behavior survives both:

- `ext.exl3_gemv(...)` path (`EXL3_GEMV_BSZ1=1`)
- packed `bc.run_alloc(...)` small-row path (`EXL3_GEMV_BSZ1=0`)

The clean path is:

- `reconstruct_hgemm(...)`

This suggests either:

1. packed EXL3 small-row output is not fully deterministic / not fully overwritten in some cases, or
2. packed EXL3 small-row math has shape/order/allocator-sensitive behavior that changes indexer top-k enough to alter target logits, or
3. `bc.run_alloc` and `ext.exl3_gemv` share a lower-level packed buffer/cache/extension path with stale state, even though the Python code branches differ.

### `exllamav3/modules/mla.py`

Relevant function:

```text
_glm_indexer_forward(...)
```

Focus on these projection calls:

```python
q = idx_linear_forward(self.glm_indexer_wq_b, "wq_b", q_resid).view(bsz, s, nH, hd)
k = idx_linear_forward(self.glm_indexer_wk, "wk", x)
wp = idx_linear_forward(self.glm_indexer_weights_proj, "weights_proj", x)
```

`wq_b` or `wk` reconstruct cleans; `weights_proj` alone does not.

## Suggested fix strategy for next session

### Step 1 - Keep diagnostic env, do not promote yet

Keep `GLM_IDX_RECONSTRUCT` as a diagnostic switch for now. Do not silently make it default until a quick perf/quality check is run.

### Step 2 - Compare packed vs reconstruct locally for indexer projections

Add a narrow probe around `_glm_indexer_forward` or `EXL3QuantLinear.forward()` for indexer `wq_b`/`wk`:

- run packed small-row output
- run reconstruct output for the same input
- compute local max/mean diff, top-k consequences if feasible
- compare under clean vs bad allocator timing

Important: compare **inside the same run** to avoid normal run-to-run allocator drift.

Potential env/probe name:

```bash
GLM_IDX_COMPARE_RECONSTRUCT=wq_b,wk
```

Log per layer:

```text
layer, tag, rows, in_features, out_features, max_abs_diff, mean_abs_diff, argmax/topk drift summary
```

### Step 3 - Test targeted fallback as a candidate fix

Candidate minimal fix options:

1. Runtime fallback for GLM indexer `wq_b` only:

```text
if this EXL3 linear key contains `.self_attn.indexer.wq_b` and rows <= AUTO_RECONSTRUCT_THRESHOLD:
    use reconstruct_hgemm
```

2. Runtime fallback for GLM indexer `wk` only.
3. Runtime fallback for both `wq_b` and `wk`.
4. Env-gated fallback first, default later after validation:

```bash
GLM_IDX_RECONSTRUCT=wq_b
```

Given current evidence, `wq_b` alone is the most attractive first mitigation because it cleaned graph-off and graph-on.

### Step 4 - Validate correctness first, then performance

Correctness smoke:

```bash
GLM_IDX_RECONSTRUCT=wq_b \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 GLM_F9_NONSM120_TF32=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_mtp_cache_mutation.py \
  --tensor_p --max_chunk 512 --setup_stage load --target_blind_to_draft \
  --defer_draft_cache_alloc --single_prefix_branch
```

Expected:

```text
334 -> 61789
```

Fast-iterate benchmark only after correctness:

```bash
GLM_IDX_RECONSTRUCT=wq_b \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 GLM_IDX_PREFILL_QUERY_TILE=512 \
GLM_IDX_PREFILL_KEY_TILE=8192 GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=1 GLM_F9_NONSM120_TF32=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/bench_step3_decode_vs_ctx.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --lengths 16384 --n_warm 4 --n_meas 48 --max_chunk 2048 \
  --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml \
  --tensor_p --sparse_only
```

Record both prefill and decode throughput plus `gen:` quality in `GLM/experiment_result.md`.

## Things not to repeat unless something changes

- Do not chase CUDA graph capture first: graph-off still fails.
- Do not chase synchronization: `torch.cuda.synchronize()` after draft-cache construction fails.
- Do not chase live draft-cache KV tensors: deferred draft cache reports zero tensors/bytes.
- Do not chase generic memory pressure: retained 88 MiB dummy CUDA allocation without draft cache is clean.
- Do not assume custom GEMV alone is guilty: `EXL3_GEMV_BSZ1=0` still fails.
- Do not promote MTP runtime by acceptance-rate/generation behavior until this packed EXL3 small-row issue is fixed or a targeted fallback is validated.

## Documentation already updated

Detailed experiment entries are in:

```text
GLM/experiment_result.md
```

Older broad handover remains in:

```text
GLM/HANDOVER_mtp_draft_cache_allocation_blocker_2026-07-07.md
```

This file is the focused handover for the next fix session.
