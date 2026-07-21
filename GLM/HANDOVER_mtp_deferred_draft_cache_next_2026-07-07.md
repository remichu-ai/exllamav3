# GLM MTP deferred draft-cache allocation handover — 2026-07-07

## Goal

Investigate and fix the first remaining MTP blocker:

> Allocating `Cache(draft_model, ...)` before the target prefix can perturb target output. Deferring draft-cache allocation until after target token0 appears promising, but the current deferred path creates a draft cache whose tensors are not materialized (`k_cache is None`) and MTP forward crashes.

The next session should focus only on **draft-cache allocation/materialization timing**, not MTP acceptance rate or speed.

## Current recommendation / guardrail

Keep MTP disabled from promotion:

```text
mtp_force_reject=True
```

Use this correctness-control runtime while debugging:

```text
GLM_PREFILL_PIPELINE=1
GLM_PREFILL_PIPELINE_GRAPH=0
GLM_B12X_DECODE_GRAPH=0
GLM_IDX_DECODE_GRAPH=0
GLM_IDX_SCORE_GRAPH=0
```

Why: `GLM_PREFILL_PIPELINE_GRAPH=0` removes the separate target-only step-0 graph flip, so remaining failures are more likely draft-cache allocation/runtime-state related.

## Key files

- Probe to modify/run: `GLM/probe_mtp_cache_mutation.py`
- Main findings log: `GLM/experiment_result.md`
- Previous broader handover: `GLM/HANDOVER_mtp_target_cache_determinism_next_2026-07-07.md`
- Cache implementation: likely under `exllamav3/cache/` and model/cache init paths in `exllamav3/model/`
- MLA cache write crash site: `exllamav3/modules/mla.py`, around `_latent_write_paged(...)` / `forward_cache_latent(...)`

## Known facts

### 1. Original blocker remains with preallocated draft cache

With MTP loaded/attached and draft cache allocated before target load/prefix, repeated target-only prefix runs are unstable even when target ignores draft verifier params:

```text
(334, 61789)
(14364, 26582)
(334, 3851)
```

This happens with:

```text
GLM_PREFILL_PIPELINE=1
GLM_PREFILL_PIPELINE_GRAPH=0
GLM_B12X_DECODE_GRAPH=0
GLM_IDX_DECODE_GRAPH=0
GLM_IDX_SCORE_GRAPH=0
```

Logs:

```text
GLM/logs/glm_mtp_graph0_attach_prefix_repeats_blind_20260707.log
GLM/logs/glm_mtp_graph0_attach_prefix_repeats_verifierparams_20260707.log
```

Conclusion: graph-off is not sufficient. Preallocated `Cache(draft_model, ...)` can still perturb target path.

### 2. Deferred allocation after target token0 looks promising but currently crashes

Command shape tested:

```bash
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0 \
GLM_B12X_DECODE_GRAPH=0 GLM_IDX_DECODE_GRAPH=0 GLM_IDX_SCORE_GRAPH=0 \
GLM_IDX_RECONSTRUCT=wq_b ... \
  GLM/probe_mtp_cache_mutation.py --tensor_p --max_chunk 512 \
  --setup_stage attach --single_prefix_branch --no_sample \
  --defer_draft_cache_alloc --defer_draft_cache_after_prefix
```

Log:

```text
GLM/logs/glm_mtp_graph0_singleprefix_defer_after_prefix_draft_forward_corrected_20260707.log
```

Important result before crash:

```text
[draft cache] allocated after target token0
[draft cache after target token0] tensors=0 bytes=0 mib=0.00 devices=[]
[branch] base token0=334; copied 29 cache rows page0->scratch page1
[branch direct] token0=334 token1=61789
```

Then MTP forward crashes:

```text
TypeError: 'NoneType' object does not support item assignment
```

Stack:

```text
GLM/probe_mtp_cache_mutation.py:818 main
  run_mtp_draft(...)
GLM/probe_mtp_cache_mutation.py:388 run_mtp_draft
  state = draft_model.forward(...)
exllamav3/model/model.py:278 forward
  y = self.forward_ls(x, params)
exllamav3/model/model_ls.py:364 forward_ls
  x = module.forward(x, params)
exllamav3/modules/transformer.py:370 forward
  y = self.attn.forward(y, params)
exllamav3/modules/mla.py:861 forward
  o = self.forward_cache_latent(x, bsz, seqlen, params)
exllamav3/modules/mla.py:3012 forward_cache_latent
  self._latent_write_paged(k_cache, latent_new, cs, seqlen, ...)
exllamav3/modules/mla.py:1604 _latent_write_paged
  k_cache[page, tok_off:tok_off + chunk, 0, :] = latent_new[q:q + chunk]
TypeError: 'NoneType' object does not support item assignment
```

Interpretation: after `draft_model.attach_to(model)`, constructing `Cache(draft_model, ...)` late returns a `Cache` object, but its per-layer tensors are not allocated/materialized. `print_cache_summary` shows zero tensors.

### 3. Preallocated copied-prefix MTP draft does not further mutate target once prefix exists

With preallocated draft cache, copied-prefix branch sometimes lands on bad token0 (`14364`). In that case, inserting an MTP draft forward did not further mutate target state:

```text
[branch] base token0=14364
[branch direct] token1=26582
[state] changed_entries=0
[branch mtp] token1_after_branch=26582
[compare] token1_match=True
[compare] max_logit_diff=0
```

Log:

```text
GLM/logs/glm_mtp_graph0_singleprefix_draft_forward_20260707.log
```

This does **not** clear MTP, because the prefix was already on the bad path before the MTP draft action.

## Where to inspect first

Start by understanding why this code path creates an empty draft cache after attach:

```python
# GLM/probe_mtp_cache_mutation.py, single_prefix_branch deferred block
if need_draft_cache and draft_cache is None and args.defer_draft_cache_after_prefix:
    draft_cache = Cache(
        draft_model,
        max_num_tokens=cache_tokens,
        layer_type=CacheLayer_fp16,
        max_batch_size=1,
    )
    print_cache_summary("draft cache after target token0", draft_cache)
```

Hypotheses to check:

1. `draft_model.attach_to(model)` mutates draft modules/layers so `Cache(draft_model, ...)` no longer sees normal cache-bearing modules.
2. The MTP component has no active devices or no modules assigned after attach, so `Cache` allocates nothing.
3. `Cache` allocation is lazy and requires a model loaded/placed state that is lost after attach.
4. Draft cache should be built **before** `attach_to`, then not touch target allocator until after prefix — maybe by CPU/meta allocation or delayed tensor materialization.
5. There is a missing explicit `draft_cache.update_cache_tensors()` / `create_state_tensors()` / similar allocation call after late construction.

Use repo search/reads for:

```text
class Cache
CacheLayer_fp16
attach_to
cache.layers
max_num_tokens
```

## Minimal next experiments

### A. Cache materialization matrix

Add or run a small probe mode that prints `print_cache_summary` for draft cache at these points:

1. Before `draft_model.load()`
2. After `draft_model.load()` before `attach_to`
3. After `attach_to`
4. After target token0, without attach
5. After target token0, with attach

For each, print:

- `draft_model.active_devices`
- number of modules in `draft_model`
- modules that should own cache layers
- `len(draft_cache.layers)`
- how many `layer.k` / `layer.v` are non-None
- device list and bytes

Success criterion: identify exactly which transition makes `Cache(draft_model, ...)` produce zero tensors.

### B. Deferred allocation with materialization fix

After finding the correct materialization path, rerun:

```bash
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0 \
GLM_B12X_DECODE_GRAPH=0 GLM_IDX_DECODE_GRAPH=0 GLM_IDX_SCORE_GRAPH=0 \
GLM_IDX_RECONSTRUCT=wq_b ... \
  GLM/probe_mtp_cache_mutation.py --tensor_p --max_chunk 512 \
  --setup_stage attach --single_prefix_branch --no_sample \
  --defer_draft_cache_alloc --defer_draft_cache_after_prefix
```

Required result:

```text
base token0=334
branch direct token1=61789
MTP draft forward runs without crash
[state] changed_entries=0
[compare] token1_match=True
[compare] max_logit_diff=0 or tiny bounded drift
```

### C. Repeat stability after deferred materialized cache

If B passes, run repeated target/MTP branch checks in one process. The critical criterion is that target prefix must not alternate among:

```text
334 -> 61789
334 -> 3851
14364 -> 26582
```

## Exact env block used in current tests

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2 \
GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_MLA_B12X_EXTEND=1 \
GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
GLM_B12X_DECODE_GRAPH=0 GLM_IDX_DECODE_GRAPH=0 \
GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=0 \
GLM_DSA_GATHER=1 GLM_DSA_GATHER_MIN_CTX=32768 \
GLM_MLA_DECODE_EINSUM_FP16=1 \
GLM_DSA_PREFILL_GATHER=1 \
GLM_IDX_PREFILL_QUERY_TILE=512 GLM_IDX_PREFILL_KEY_TILE=8192 \
GLM_MLA_LATENT_QSUB=16 EXL3_GEMV_BSZ1=1 \
GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0 \
GLM_F9_NONSM120_TF32=1 GLM_IDX_RECONSTRUCT=wq_b
```

Model command base:

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_mtp_cache_mutation.py \
  -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0 \
  --tensor_p --max_chunk 512 --reserve 16,16,5,2,2 \
  --placement_yaml GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
```

## Reporting requirements

After every run, update `GLM/experiment_result.md` with:

- exact command/env
- model path
- GPU/device settings
- cache size/prompt tokens/max chunk
- correctness result (`token0`, `token1`, MTP draft token/stage if any)
- whether draft cache tensors were materialized
- conclusion/next action

No prefill/decode throughput is required for these correctness-only probes, but explicitly state that no speed was measured.

## Stop conditions

Stop and report before MTP promotion if any of these persist:

- target prefix alternates among `334`, `14364`, or token1 `3851`
- deferred draft cache has zero tensors
- MTP draft forward mutates target cache/module state
- force-reject generation differs from target-only generation

Only after deferred/materialized draft cache is stable should the next session move to force-reject MTP generator validation.
