# GLM-5.2 Sparse HF Reference Handover — 2026-07-06

## Read this first

We changed the correctness goalpost from generation-only symptoms to HF-reference
comparison. The sparse result is encouraging, but it is not a license to promote
MTP.

Recent commits:

- `4de8af5` — `Add GLM HF reference mini validation gate`
- `74794f8` — `Add GLM sparse HF reference gate`
- `257ba23` — `Log GLM 16k sparse target sanity`
- `56cbf63` — `Log GLM target replay margin probes`
- `5a06db9` — `Log GLM dense cached graph-off control`
- `efc9dae` — `Log GLM dense cached drift localization`
- `2d1506f` — `Log GLM dense cached layer drift`

Primary experiment log entries:

- `GLM/experiment_result.md`, `2026-07-06 21:52 +08`
- `GLM/experiment_result.md`, `2026-07-06 22:05 +08`
- `GLM/experiment_result.md`, `2026-07-06 22:15 +08`
- `GLM/experiment_result.md`, `2026-07-06 22:23 +08`
- `GLM/experiment_result.md`, `2026-07-06 22:32 +08`
- `GLM/experiment_result.md`, `2026-07-06 22:35 +08`
- `GLM/experiment_result.md`, `2026-07-06 22:37 +08`
- `GLM/experiment_result.md`, `2026-07-06 22:40 +08`

Developer advice source:

- `GLM/expert_advice.md`

## What we proved

### Fixed sparse HF logit/top-k fixture is built

The original next action is done. `GLM/build_sparse_hf_fixture.py` built:

```text
GLM/fixtures/glm_sparse_hfref_mini4096_fixture.json
```

On repaired HF-reference mini:

```text
/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer-hfref-idx
```

At 4096 tokens, fixed input IDs, selective `index_topk=2048`:

```text
topk_mean_recall_min: 0.99
top20_logit_overlap_min: 10
topk_pass: true
logits_pass: true
overall: true
```

This gives inspectable HF-vs-ExLlama sparse evidence beyond scalar PPL.

### Dense/BF16 mini sanity passed

On repaired HF-reference mini:

```text
/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer-hfref-idx
```

BF16 ExLlama vs HF/Transformers at 512 tokens:

```text
ExLlama PPL: 341141.240916
HF PPL:      342224.213045
delta:       ~0.32%
```

This is only an architecture sanity check. The absolute PPL is meaningless
because the model is a 4-layer truncated mini.

### Sparse DSA mini gate passed

At 4096 tokens, `index_topk=2048` is selective, so this actually exercises sparse
DSA top-k/masking.

BF16 ExLlama sparse vs HF/Transformers sparse:

```text
ExLlama sparse PPL: 410123.650773
HF sparse PPL:      410590.250125
delta:              ~0.11%
```

This is the strongest positive signal so far: basic sparse DSA architecture on
the repaired mini appears aligned with HF.

### Cached sparse-prefill mini did not collapse

Command used `GLM/test_sparse_prefill_correctness.py` on the repaired mini at
4096 context and 32 decode tokens.

Result:

```text
dense prefill:  non-degenerate
sparse prefill: non-degenerate
exact match:    19/32 = 59.4%
first divergence: decode token 19
```

Interpretation: cached sparse prefill did not collapse on the repaired mini, but
dense-vs-sparse exact token identity is not the main oracle because HF's native
architecture is sparse.

### Full 2.25bpw sparse 16k target-only sanity passed, but did not improve speed

No-MTP full sparse target run:

```text
model: /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0
placement: GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
CUDA_VISIBLE_DEVICES=0,6,7,2,1
reserve: 16,16,5,2,2
length: 16384
max_chunk: 2048
```

Result:

```text
prefill: 1356.8 tok/s
TTFT:    12076 ms
decode:  22.61 tok/s
gen:     tokens=51 unique=41 max_run=1 coherent
```

Conclusion: the full sparse production path can generate coherently without
MTP, but this run is below the current promoted 16k baseline
`1394.7 prefill / 24.75 decode`, so do not promote it.

### Target-only replay is still unstable before MTP

A no-draft, all-normal target replay with current oracle and zeroed cache failed
at step 0:

```text
[oracle] mode=current ids=[14364, 26582, 7036, 25, ...]
[replay] step=00 mode=N in=198 expected=14364 got=3078 ok=False
top=[3078, 334, 14364, 21989, 565] topk=False
```

This is a target-only failure: no draft load, no draft attach, no borrowed MTP
`lm_head`, and no verifier-mode call. Therefore MTP setup attribution is still
blocked.

### Same-prefix margins explain some flips, but not the cached drift

`GLM/probe_mtp_same_prefix_logits.py` was run for:

- sparse recompute
- sparse cached
- dense recompute
- dense cached

Important results:

- `after_334` (`61789` vs `3851`) is genuinely low-margin. Example:
  dense recompute margin `0.046875`.
- `replay_323` (`279` vs `13523`) can be an exact BF16-resolution tie:
  `{279: 21.109375, 13523: 21.109375}`.
- `dense_late` (`11696` vs `90184`) is also low-margin; sparse recompute saw
  margin `0.015625`.
- Cached `initial` drift is too large to dismiss as only a close-logit tie.
  Sparse cached had `max_abs_diff=9.5908203` vs run 0, and dense cached had
  `max_abs_diff=7.5244141` / `5.8945312` in flipped runs.

### Dense controls were diagnostic only

Dense was used only to isolate whether the failure is sparse-specific. It is not
the desired production path.

Dense cached graph-off still drifted with sparse DSA off, b12x sparse paths off,
and decode/indexer graph toggles off:

```text
GLM_MLA_B12X_LATENT=0
GLM_MLA_B12X_EXTEND=0
GLM_DSA_SPARSE=0
GLM_DSA_GATHER=0
GLM_DSA_PREFILL_GATHER=0
GLM_B12X_DECODE_GRAPH=0
GLM_IDX_DECODE_GRAPH=0
GLM_IDX_SCORE_KERNEL=0
GLM_IDX_SCORE_GRAPH=0
```

This proved there is a lower-level cached-vs-recompute drift problem too. It
does **not** mean future work should stay in dense mode.

### Dense cached drift localization, for context only

Under dense graph-off env, same `initial` prefix:

```text
recompute argmax=334
cached    argmax=14364
final max_abs_diff=8.3388672
first_divergent_segment=segment:rtx6000_a
first_divergent_layer_boundary=layer=13 event=mlp_norm
```

Interpretation: cached-vs-recompute drift starts small and is amplified by
depth/norms. Layer 13 MLP norm is the first `1e-3` threshold crossing in this
dense control, not proof that RMSNorm itself is the root cause.

## Important caveats

The original Phase 1 mini is not a valid HF sparse oracle by itself:

```text
/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer
```

It intentionally omitted DSA indexer tensors. HF constructs indexers for
non-shared layers and initialized missing indexer weights randomly. For HF sparse
checks, use the repaired copy:

```text
/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer-hfref-idx
```

The repaired copy adds 15 BF16 indexer tensors for layers 0/1/2 copied from:

```text
/home/remichu/gallama/models/GLM-5.2-Full
```

No proof yet for:

- full 78-layer GLM sparse correctness
- chunked sparse prefill correctness at 16k/32k/64k
- b12x sparse prefill correctness
- tensor-parallel/pipeline correctness
- CUDA graph correctness
- MTP correctness
- serving request reuse correctness
- stable target-only cached replay

MTP must remain not promotable until the base target path is stable.

## What not to do next

Do not jump directly back to MTP prod.

Do not continue dense-only debugging as the main line. Dense was a control to
show that cached-vs-recompute drift is not exclusively sparse DSA. The next work
must return to sparse, because sparse is the runtime path we need.

Previous MTP work showed target replay instability and target-state perturbation.
The sparse mini result reduces suspicion that the basic DSA math is wrong, but it
does not explain or fix those MTP failures.

Do not use dense-vs-sparse exact generated-token match as the primary correctness
oracle. HF's native GLM DSA architecture is sparse, so HF sparse should be the
authority.

Do not treat PPL alone as final proof. PPL is a coarse gate and can hide localized
top-k/logit mismatches.

## Next session plan

### 1. Localize sparse cached-vs-recompute drift

This is the next main task. Use sparse, not dense, because sparse is the target
runtime path.

Run `GLM/probe_mtp_internal_drift.py` for the `initial` prefix under the sparse
stack, comparing sparse recompute vs sparse cached:

```text
model: /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0
placement: GLM/glm5_2_placement_5gpu_f7_tensorp.yaml
CUDA_VISIBLE_DEVICES=0,6,7,2,1
reserve: 16,16,5,2,2
prefix_case: initial
level: segment first
zero_target_cache: true
```

Use sparse env:

```text
GLM_MLA_MODE=latent
GLM_MLA_B12X_LATENT=1
GLM_MLA_B12X_EXTEND=1
GLM_DSA_SPARSE=1
GLM_MLA_ABSORBED=0
GLM_DSA_GATHER=1
GLM_DSA_PREFILL_GATHER=1
GLM_DSA_GATHER_MIN_CTX=32768
GLM_MLA_DECODE_EINSUM_FP16=1
GLM_IDX_PREFILL_QUERY_TILE=512
GLM_IDX_PREFILL_KEY_TILE=8192
GLM_MLA_LATENT_QSUB=16
GLM_PREFILL_PIPELINE=0
GLM_PREFILL_PIPELINE_GRAPH=0
```

Start with graph/indexer toggles matching the production sparse debug path:

```text
GLM_B12X_DECODE_GRAPH=1
GLM_IDX_DECODE_GRAPH=1
GLM_IDX_SCORE_KERNEL=1
GLM_IDX_SCORE_GRAPH=1
EXL3_GEMV_BSZ1=0
GLM_F9_NONSM120_TF32=1
GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2
```

If segment-level sparse drift localizes to `rtx6000_a`, rerun level `layer`
with `--layer_segment rtx6000_a`.

Success criteria:

- identify first sparse segment/layer boundary where cached diverges from
  recompute
- distinguish low-margin token flips from large distribution drift
- update `GLM/experiment_result.md`
- keep MTP untouched

### 2. Only use dense as a control

Dense controls already showed cached drift exists below sparse. Do not keep
debugging dense unless a sparse result needs a control comparison.

Acceptable dense follow-up only if needed:

- layer-13 `mlp_norm` detail for the exact dense graph-off case, to confirm the
  norm only amplifies incoming drift

But sparse localization should happen first.

### 3. Return to MTP only after sparse target-only stability is restored

Goal: MTP promotion requires a stable no-MTP target oracle.

First recover a stable target-only replay baseline:

- no draft load
- no draft attach
- no borrowed MTP `lm_head`
- same prompt/token sequence
- fixed oracle tokens or current-oracle mode, but be explicit

Then rerun the MTP setup isolation matrix:

- `--draft_setup none`
- `--draft_setup construct`
- `--draft_setup load`
- `--draft_setup attach`
- `--draft_setup verifier_params`

Only after target-only replay is stable should the session continue isolating:

- draft load side effects
- attach side effects
- borrowed target `lm_head`
- `g_tensor_cache` or EXL3 shared/static scratch
- CPU argmax vs GPU argmax
- reconstruct path vs normal EXL3 path

MTP promotion criteria:

- target-only replay stable
- target + draft setup stable
- injected draft forward alone stable
- borrowed/sample path stable
- no target cache/state mutation after draft calls
- generation matches verifier behavior or force-rejects safely

Until then keep:

```text
mtp_force_reject=True
```

## Logging requirements

Every run must update:

```text
GLM/experiment_result.md
```

For benchmarks, record both prefill and decode. For correctness gates, explicitly
state that no benchmark throughput was measured.

Use tmux for long runs and log to `GLM/logs/` or `/home/remichu/logs/`.
