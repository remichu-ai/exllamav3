# GLM MTP Target Logit Stability Plan

**Date:** 2026-07-06 +08
**Scope:** GLM-5.2 target-only instability seen while debugging MTP.
**Status:** MTP remains gated (`mtp_force_reject=True`) until target verifier
behavior is understood at the logit level.

## Current position

Token-ID comparison alone is too brittle for this problem. In low-precision,
multi-GPU inference, two top tokens can have nearly identical logits. If the
margin is tiny, different CUDA kernels, accumulation order, graph state, or
quantization noise can flip greedy argmax without implying a meaningful model
quality failure.

However, not every flip should be dismissed as expected. The fresh-process
matrix found three different classes:

1. **Sparse recompute:** early branch flips happen even with no KV-cache reuse
   and one fresh Python process per sequence.
2. **Dense recompute:** early branch is mostly stable, but a later
   `11696`/`90184` branch flips and appears likely to be a near-tie.
3. **Dense cached:** early branch can still flip with DSA and b12x sparse paths
   disabled, so cached inference has an additional instability.

The next goal is to classify each mismatch as either:

- **expected near-tie numerical drift**, or
- **real inference-path divergence with a meaningful logit margin**.

## Why same weights and same input can still flip

This is not expected to be RNG randomness. More likely causes:

1. **Close logits plus low precision**
   - BF16/TF32 matmuls, low-bit EXL3 weights, and fused kernels can change tiny
     margins.
   - Lower bpw makes this worse because quantization error consumes more of the
     logit margin budget.

2. **Sparse indexer/top-k instability**
   - In sparse mode, close indexer scores can choose different key blocks.
   - A small indexer top-k change can create a much larger downstream token
     branch change.

3. **Cached-path state or graph reuse**
   - Dense cached flips without DSA sparsity suggest stale/static runtime state,
     cache row contents, graph buffers, or cache-position behavior may matter.

4. **Multi-GPU ordering and transfers**
   - Cross-device copies, P2P/CPU bounce, and asynchronous scheduling can expose
     missing syncs or order-sensitive math.

5. **Kernel-specific quant/fused behavior**
   - EXL3 quant kernels, MoE fused kernels, TF32 fallback, bsz1 fast paths, and
     CUDA graph capture can be deterministic in normal use but not bit-identical
     across process starts or cached/recompute paths.

## What to measure instead of final token IDs

Do not compare generated sequences after the first mismatch as if they are the
same test. Once token 0 differs, all later prefixes differ.

For each suspect prefix, compare logits at the **same prefix**:

- CPU fp32 copy of logits before argmax
- top-20 token IDs and logit values
- top-1/top-2 margin
- logit values for known branch candidates
- max absolute logit diff across runs
- mean absolute logit diff across runs
- top-k overlap/rank agreement
- KL divergence and Jensen-Shannon divergence over softmax distributions

KLD is useful but not sufficient by itself. Whole-vocab KL can look tiny while
argmax flips, and tail logits can add noise. Always pair KLD/JS with top-token
margin and top-k overlap.

## Branches to inspect first

Use the same prompt as `GLM/probe_mtp_target_recompute_oracle.py`:

```text
Write a concise technical note about why speculative decoding preserves greedy
output when every drafted token is verified by the target model.
```

Priority branch probes:

| Prefix condition | Candidate tokens | Why |
|---|---:|---|
| initial prompt | `334`, `14364`, `15680` | early branch flips across sparse and dense cached runs |
| after token `334` | `61789`, `3851` | known second-token branch after `334` |
| replay/cached branch | `279`, `13523` | prior replay failure at step 8 |
| dense late branch | `11696`, `90184` | likely near-tie; one log showed argmax/top-k ordering disagreement |

For each row, run the same-prefix logit dump under:

1. sparse recompute
2. sparse cached
3. dense recompute
4. dense cached

## Quant comparison

Run the same logit-stability probes on both quant levels:

| Quant | Path |
|---|---|
| 2.25bpw current sparse target | `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0` |
| 3.0bpw comparison target | `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-3.0bpw-idx6.0` |

The 3.0bpw model directory exists as of 2026-07-06. Verify it loads with the
same placement/reserve before trusting comparison results.

Expected interpretation:

- If 3.0bpw increases margins and removes early flips, quantization noise is a
  primary contributor.
- If 3.0bpw still flips with similar margins, suspect cached/runtime/sparse
  path state rather than only quantization.
- If sparse still flips but dense stabilizes at 3.0bpw, focus on DSA indexer
  score margins and selected-block differences.

## MTP relevance

Using MTP depth at most 3 limits the number of draft tokens proposed per round,
but it does not remove the core requirement:

```text
same prefix -> normal target logits ~= verifier target logits
```

For promotion, do not require exact token-ID equality at every near tie. Instead:

- Accept near-tie argmax flips only when candidate margins are tiny and logits
  otherwise match closely.
- Reject MTP if normal-vs-verifier differences have meaningful margins or
  noticeably different top-k distributions.
- Reject MTP if cached target path changes early branches in a way not explained
  by near-tie margins.

Depth 3 is acceptable only after the target verifier path is shown to preserve
the target distribution for the same prefix, up to expected low-margin numerical
drift.

## Next implementation task

Add or extend a probe to dump same-prefix logits for the branch table above.
Recommended output per run:

```text
case=<sparse_recompute|sparse_cached|dense_recompute|dense_cached>
model=<2.25bpw|3.0bpw>
prefix_name=<initial|after_334|replay_323|dense_late>
top20=[(token, logit), ...]
candidate_logits={334: ..., 14364: ...}
margin_top1_top2=...
max_abs_diff_vs_ref=...
mean_abs_diff_vs_ref=...
kl_vs_ref=...
js_vs_ref=...
top20_overlap_vs_ref=...
```

Use tmux and logs for full-model runs. After each run, update
`GLM/experiment_result.md` with the model path, placement, env, cache size,
prompt/prefix tokens, and the margin/KLD results. These are correctness probes,
so prefill/decode throughput is N/A unless a benchmark is explicitly run.

## 2026-07-06 2.25bpw same-prefix findings

Implemented `GLM/probe_mtp_same_prefix_logits.py` and
`GLM/run_mtp_same_prefix_logits.sh`. The 2.25bpw same-prefix matrix completed
for sparse recompute, sparse cached, dense recompute, and dense cached. Full
details are logged in `GLM/experiment_result.md` and
`GLM/logs/glm_mtp_same_prefix_logits_20260706.log`.

Classification:

- `279`/`13523` and `11696`/`90184` are low-margin tie-class branches. Token-ID
  flips here are expected numerical drift candidates if the rest of the
  distribution remains close.
- Sparse `after_334` flips `61789`/`3851` in both recompute and cached modes,
  so sparse path instability is real at the same prefix.
- Dense recompute stabilizes `after_334`, but dense cached still flips both the
  initial prefix (`334`/`14364`) and `after_334` in the same-prefix probe.
- Initial-prefix distributions drift substantially across repeats even when
  argmax is stable. This is not explained by only the low-margin late branches.

Updated next task:

1. Verify the 3.0bpw quant loads with the same F7 tensor-p placement and
   reserve.
2. If it loads, rerun the same-prefix matrix on 3.0bpw.
3. If 3.0bpw still shows dense cached initial-prefix drift, focus next on
   cached/runtime state and graph/static buffer isolation rather than
   quantization noise.

3.0bpw load status: blocked under the current F7 tensor-p placement. The
default reserve `16,16,5,2,2` failed before inference at segment-local
`idx=26/28`, and lower reserve `8,8,4,1.5,2` failed at `idx=24/32`. Do not
continue the 3.0bpw same-prefix matrix until a 3.0-specific placement or new
hardware capacity is available.

Follow-up correction: the machine has 8 usable GPUs, and a 3.0bpw-specific
8-GPU placement now loads:

```text
GLM/glm5_2_placement_8gpu_3bpw.yaml
CUDA_VISIBLE_DEVICES=0,6,7,2,1,3,4,5
reserve=8,8,2,1,1,1,1,1
layer split: 24/24/7/5/5/5/4/4
```

The 3.0bpw same-prefix matrix completed on this placement. Dense cached is
stable on the inspected prefixes (`334`, `8326`, `13523`, `11696` across all
repeats), so the 2.25bpw dense-cached `334`/`14364` flip is likely dominated by
quantization/low-precision margin. Sparse cached still has first-run
initial-prefix drift at 3.0bpw (`14364,334,334`), so there remains a sparse
cached/runtime issue.

Revised next task: isolate the 3.0bpw sparse cached first-run drift by rerunning
`sparse_cached` with decode/indexer/score CUDA graph flags disabled and/or by
adding a throwaway cached warmup prefix before measured repeats. If the drift
disappears, focus on graph/static-buffer initialization; if it remains, compare
cached prefill vs no-cache recompute hidden/logit state before the epilog/lm
head boundary.

Graph-off follow-up: 3.0bpw sparse cached with
`GLM_B12X_DECODE_GRAPH=0 GLM_IDX_DECODE_GRAPH=0 GLM_IDX_SCORE_GRAPH=0` produced
stable argmaxes on all inspected prefixes (`334`, `8326`, `13523`, `11696`),
so graph/static-buffer initialization likely contributes to the first-run
`14364` flip. However, initial-prefix distribution drift remains meaningful
(`JS=0.164`, top20 overlap `9/20` for run1 vs run0), so this is not fully clean.

Updated next task: keep graph flags off and add a throwaway cached warmup before
the measured sparse-cached repeats. If the measured repeats then align, the
remaining issue is first-use initialization. If they do not align, compare
cached prefill vs no-cache recompute logits/hidden state before lm-head.

Warmup follow-up: added `--warmup_repeats` to the same-prefix probe and ran
3.0bpw sparse cached graph-off with one throwaway cached warmup. Argmax stayed
stable on all inspected measured repeats, but initial-prefix distribution drift
remained (`JS=0.067` and `0.035` for measured run1/run2 vs measured run0).

Updated next task: compare cached prefill vs no-cache recompute inside the model
at the same prefix, before lm-head. The goal is to locate whether the remaining
distribution drift enters during cache population, decode attention, segment
handoff, or epilog/lm-head.
