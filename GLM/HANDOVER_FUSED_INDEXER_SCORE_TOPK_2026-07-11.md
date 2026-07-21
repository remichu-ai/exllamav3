# Handover — GLM decode fused indexer score + top-k

**Date:** 2026-07-11 +08

**Target:** GLM-5.2 3.0bpw MUL1, production sparse decode at 64k

**State:** Phase 0 capture implemented; revised two-kernel Phase 1 passed; Phase 2 default-off runtime integration passed isolated/fallback correctness but failed the 64k full-model speed gate and is not promoted

**Production behavior remains unchanged:** eager Torch score/reduction/top-k, outer sparse decode graph off

### 2026-07-11 Phase-2 result — implemented as a diagnostic, not promoted

The Phase-1 scorer is now available in the extension as
`glm_idx_fused_score_sm120`, and `_glm_indexer_forward` can compose it with the
vendored vLLM long-row selector and caller-owned ascending-index sort under the
explicit default-off `GLM_IDX_FUSED_SCORE_TOPK=1` diagnostic. Eligibility is
decode-only, full-indexer-only, actual-device SM120, FP32 contiguous
`q/k_cache`, FP16 contiguous `wp`, top-k 2048, live `T>32768`, and outer segment
graph off. Everything else uses the unchanged Torch tail; the vLLM defect at
exactly 32768 is therefore still routed around.

The compiled extension repeated the full isolated gate on both PRO 6000s and
the RTX 5090. All six fixtures and all 500-repeat eager/graph/changing-input
tests passed. Weighted `8/6/2` latency was `52.806 us/call` versus
`99.234 us/call` for Torch, a projected `0.743 ms/token` saving. The required
16k fallback run also passed after the dispatch was corrected to avoid touching
decode-only `wp` during prefill: `1412.5` prefill tok/s, `11.599 s` TTFT,
`31.34` decode tok/s, coherent `unique=41`, `max_run=1`, and no fused banner.

The decisive pinned 8-GPU 3.0bpw MUL1 64k run was coherent but slower:
`1570.8` prefill tok/s (`41.721 s` TTFT) and `22.95` decode tok/s versus the
clean production reference `1590.8 / 23.96`. Decode regressed `4.2%` despite
the isolated projection. Stop here: do not enable the flag by default, do not
run the R1/R2 promotion campaigns for this candidate, and do not reopen B2
selector work on this evidence. The implementation remains only as a
reproducible default-off diagnostic; rollback is `GLM_IDX_FUSED_SCORE_TOPK=0`
or unset.

### 2026-07-11 independent review update (supersedes the original Phase-1 scaffold)

An independent read-only review built scratch-only kernels against the six saved
real fixtures. Its revised FP32 score+head-reduction kernel measured about
`23.94-23.97 us` warm on the two RTX PRO 6000 devices and RTX 5090, with
`<= 4.7e-5` max score error versus an FP64 oracle and exact top-2048 membership
of its own score row. The comparable production Torch tail is about `103-106 us`
per call when the unchanged `weights_proj` GEMV is excluded.

Proceed with a **two-kernel** design: materialize one caller-owned FP32 score row,
then run an exact selector while that row is L2-resident. Do not restore the
16-CTA shared-K/radix-pack prototype, and do not port b12x compute: b12x's
4096-candidate cap is disqualified by the real score distribution. Reuse only its
fixed-scratch, live-device-length, capture-static, and graph-reset contracts.

The original exact-set-vs-saved-Torch-fixture gate is also superseded. Replaying
the same Torch tail changes 1-2 boundary members because the saved cuBLAS score
row differs from FP64 by as much as `1.2e-2`, while a measured rank-2048 boundary
gap is only `2.5e-4`. Gate the new scorer on `<= 1e-4` error versus FP64, exact
selection of its own score row with deterministic ascending-index tie-breaking,
and a margin-aware census versus Torch. This strengthens numerical accuracy while
avoiding an impossible bitwise membership requirement.

The next bounded step is score kernel plus the existing long-row vLLM selector and
canonical ordering. Require weighted composed latency `<= 66 us/call` across the
`8/6/2` SM120 placement and identical ordered output over 500 repeats. If ties or
latency fail, replace selection with a fixed-shape histogram/radix threshold plus
deterministic prefix compaction; kill the line if that composition also misses.
Do not integrate into the model below the existing projected `0.6 ms/token` bar.

### 2026-07-11 Phase-1 implementation result

`GLM/bench_fused_indexer_score_topk_phase1.py` now contains the isolated SM120
score kernel and the complete real-fixture/replay/latency gate. It composes the
scorer with the already-vendored vLLM persistent selector for live lengths
`>32768` and canonical ascending-index ordering. The known vLLM medium-row bug
was reproduced at exactly `32768`, so that length remains on the existing exact
Torch fallback; do not route it through vLLM.

All six 64k fixtures passed on their production devices. The scorer compiled at
128 registers with zero spills and measured about `24.2 us`. Median composed
latency was `53.776 us` on PRO 6000 #1, `52.720 us` on PRO 6000 #2, and
`52.720 us` on RTX 5090. The `8/6/2` weighted result is `53.248 us/call`, saving
`46.161 us/call` versus the same-run weighted Torch-tail median and projecting
`0.739 ms/token` across the 16 covered calls. This clears the `<=66 us/call` /
`>=0.6 ms/token` gate.

Correctness covered `<=7.77e-5` max score error versus FP64, exact top-2048
membership of the candidate score row, unique/in-range strictly ascending
output, no exact boundary ties in the six fixtures, 500 identical eager calls,
500 identical graph replays, and 500 changing-input/live-length graph replays
over `32769/65536/65537/65792` on each device. Runtime dispatch, extension
integration, and a full-model gate remain unimplemented. Proceed to Phase 2;
do not build the B2 histogram/radix selector unless this B1 path later fails its
eligible long-row integration gate.

## 1. Decision

A decode-specific fused GLM indexer is technically possible and is more worthwhile
than replacing `torch.topk` alone. Implement one bounded **SM120-only FP32
prototype** first. It should consume the existing FP32 indexer Q/K cache and head
weights and return exact, deterministic top-2048 indices without materializing the
global per-head or reduced score tensors.

Do **not** adapt the TileLang training kernel directly, and do **not** change the
indexer cache to FP8 in the first phase. Use the b12x fused indexer's cooperative
row scheduling, running-selection, cross-CTA merge, live-length, and graph-scratch
design as the architectural reference, but replace its MXFP8 scoring core with an
FP32 scoring core over ExLlama's existing contiguous cache.

The prototype is worth integrating into the model only if isolated real-input
tests project at least **0.6 ms/token** savings across the production placement.

## 2. Heterogeneous GPU dispatch — explicit answer

The first implementation is deliberately heterogeneous:

| GPU type | CUDA capability | First-phase path |
|---|---:|---|
| RTX PRO 6000 Blackwell x2 | SM120 | new fused FP32 score + head reduction + top-k |
| RTX 5090 | SM120 | new fused FP32 score + head reduction + top-k |
| RTX 4090 | SM89 | current unfused Torch path |
| RTX 3090 x4 | SM86 | current unfused Torch path |

The fallback is not the old custom `glm_idx_score`/`glm_idx_topk` pair. It is the
current production-safe tail:

```text
FP32/TF32 torch einsum Q.K
    -> ReLU
    -> torch weighted head reduction
    -> torch.topk(2048)
```

Under the production `GLM_F9_NONSM120_TF32=1` setting, the 4090/3090 fallback
uses the existing non-SM120 TF32 allowance; SM120 scoring remains FP32. The
runtime capability check must use the actual tensor device:

```python
major, minor = torch.cuda.get_device_capability(q.device)
use_fused = (major, minor) == (12, 0)
```

Never infer capability from a logical or physical ordinal.

### Full-indexer calls under the pinned 8-GPU 64k placement

Production placement: `GLM/glm5_2_placement_8gpu_3bpw_64k.yaml`, layer split
`26/24/6/5/4/4/4/5`.

| Logical GPU | Physical class | Full-indexer layers | Calls/token | Phase-1 path |
|---:|---|---|---:|---|
| cuda:0 | PRO 6000 | 0, 1, 2, 6, 10, 14, 18, 22 | 8 | fused |
| cuda:1 | PRO 6000 | 26, 30, 34, 38, 42, 46 | 6 | fused |
| cuda:2 | RTX 5090 | 50, 54 | 2 | fused |
| cuda:3 | RTX 4090 | 58 | 1 | unfused fallback |
| cuda:4 | RTX 3090 | 62 | 1 | unfused fallback |
| cuda:5 | RTX 3090 | 66 | 1 | unfused fallback |
| cuda:6 | RTX 3090 | 70 | 1 | unfused fallback |
| cuda:7 | RTX 3090 | 74 | 1 | unfused fallback |

Therefore the first prototype covers **16 of 21** score/top-k calls. This is enough
to decide whether fusion has useful end-to-end value without first building and
maintaining a portable SM86/SM89 kernel.

If the SM120 implementation passes the full gate, a second session may evaluate a
portable native-CUDA version for SM89/SM86. That is a separate optimization and
must not block or complicate the SM120 experiment.

## 3. Current math and cache contract

Decode shape at each full-indexer layer:

```text
q        [1, 32, 128] float32
k_cache  [T, 128]     float32, contiguous, address-stable
wp       [1, 32]      float16
T        about 65,536 live tokens, cache capacity 65,792
topk     2,048
```

Required score semantics for every valid position `t`:

```text
dot[h, t] = fp32_sum_d(q[h, d] * k_cache[t, d])
head[h,t] = relu(dot[h,t] * 128**-0.5)
score[t]  = fp32_sum_h((float(wp[h]) * 32**-0.5) * head[h,t])
indices   = exact top-2048 membership over score[0:T]
```

The fused kernel must read a live device-side `T`, ignore every row `>= T`, and
write only caller-owned fixed-address output and scratch buffers. Do not rely on
stale cache rows containing `-inf` or zeros.

The existing cache format is part of the experiment control. Do not add an FP8
mirror, quantize Q/K, change prefill cache writes, or alter shared-indexer scheduling
in Phase 1.

## 4. Performance accounting

Current promoted 3.0bpw 64k clean result:

```text
prefill 1590.8 tok/s, TTFT 41.197 s
decode  23.96 tok/s ~= 41.7 ms/token
generation coherent, unique=41, max_run=1
```

Instrumented 64k profile over the 21 full-indexer calls:

| Fuseable region | Instrumented ms/token |
|---|---:|
| `idx.score`: Q.K + ReLU | 1.017 |
| `idx.wp`: weighted 32-head reduction | 1.388 |
| `idx.topk`: `torch.topk(2048)` | 1.464 |
| **Total** | **3.869** |

The previously quoted 2.48 ms included only `idx.score + idx.topk`; a truly fused
kernel also replaces `idx.wp`. Do not compare the raw 3.869 ms directly with the
clean 41.7 ms wall because CUDA-event instrumentation raised the profiled wall to
56.88 ms. A crude wall deflator puts the clean fuseable budget near 2.8 ms/token,
so the absolute ceiling remains roughly 6-7%.

Realistic expectation:

- about 2-3% decode improvement if SM120 fusion is strong;
- 4% is a stretch;
- top-k-only work is not enough: the best isolated vLLM selector plus canonical
  ordering saved only about 0.30 ms/token over all 21 calls.

### Predeclared speed kill threshold

Require at least **0.6 ms/token projected total savings** before model integration.
Because Phase 1 replaces only 16 calls, the weighted SM120 operator result must save
at least:

```text
0.6 ms / 16 = 37.5 us per fused call on average
```

Measure the three SM120 devices separately and weight by their production call
counts `8/6/2`. Compare against the entire reference tail, not `torch.topk` alone:

```text
torch Q.K + ReLU + weighted head reduction + torch.topk
```

If the candidate misses this threshold, stop. Do not run a full 64k model gate and
do not try a wide tuning sweep.

## 5. Why the TileLang example is not the implementation base

Reference:

```text
/mnt/nvme2n1/gallama2/minimaxm3/tilelang/examples/
  dsa_sparse_finetune/indexer_topk_reducesum.py
```

It is a training/prefill-oriented kernel:

- Q and K share one `seq_len` symbol;
- it launches one CTA per query, so decode Q=1 exposes one CTA;
- it scans K in blocks of 32;
- it holds `2 * topk = 4096` values/indices and repeatedly bitonic-sorts them;
- it emits a selected-score softmax that sparse decode does not consume;
- its normal interface uses BF16, while the SM120 production reference is FP32;
- it does not provide ExLlama's fixed-address live-length replay contract.

Adapting all of those properties would amount to writing a new decode kernel. The
file remains useful as a math/reference test only.

## 6. Why b12x is the architectural scaffold, not a drop-in

Reference:

```text
/mnt/nvme2n1/gallama2/minimaxm3/b12x/b12x/attention/indexer/fused_indexer.py
```

Useful existing design:

- GLM production shape policy: 32 index heads, top-2048, rows 1-16;
- multiple CTAs can cooperate on one long decode row;
- local running selection plus exact cross-CTA merge;
- fixed-capacity caller-owned output and scratch;
- live device lengths and capture-static dispatch;
- no global score tensor;
- tested graph-state reset protocol.

It is not directly usable because its scorer consumes:

```text
q_bytes        uint8 view of MXFP8 Q
k_quant_bytes  uint8 MXFP8 K cache
k_scales       float32 per-row scales
```

The contiguous `run_fused_indexer_mla` wrapper also currently forces one CTA per
row. The prototype must expose the cooperative multi-CTA long-row path for the
contiguous loader; a single CTA scanning 64k is not an acceptable decode design.

Do not reuse the already rejected standalone b12x/vLLM medium-row top-k logic. The
real GLM layer-1 score distribution overflowed its candidate assumption and selected
only 1168/2048 correct members. Reuse only designs whose exactness is proved again on
the fused scorer's real output distribution.

## 7. Correctness risks and exact gates

Existing captured layer-1 score fixture at width 32,768:

```text
rank-2048 threshold = 158.11788940429688
rank-2049 score     = 158.11544799804688
boundary gap        = 0.00244140625
values within 0.01  = 10
values within 0.1   = 103
```

This boundary is too tight to assume an FP8/BF16 scorer preserves membership. A
carefully ordered FP32 implementation can plausibly pass; the older scalar FP32
score kernel measured about `2.7e-7` max score error and retained top-k membership,
but its long-context launch mapping was slower than Torch.

For every captured real row, require all of the following:

1. Exact selected-index **set** equality with the Torch reference.
2. Exactly 2,048 unique indices.
3. Every index satisfies `0 <= index < live_T`.
4. Candidate score at every selected index matches the reference closely enough to
   explain any membership result; log max/mean absolute score error and boundary
   margins.
5. Identical input, 500 graph replays: exact ordered output equality on every replay.
6. Changing inputs and live lengths, 500 graph replays: exact set equality with a
   fresh Torch reference on every replay.
7. Test live lengths around the production boundary, including 32,768, 32,769,
   65,536, 65,537, and the real cache capacity 65,792.

### Output ordering is part of correctness

Sparse attention mathematically consumes a set, but different gather order changes
floating-point accumulation order in the downstream BMM. Prior graph work showed that
unordered selection could create replay drift even when membership was unchanged.

The fused kernel must therefore emit deterministic order. Preferred choices:

1. stable score-descending order with a defined index tie-break; or
2. canonical ascending numeric index order.

Include the ordering work in candidate latency. Do not benchmark an unordered fast
output and add sorting only after the speed gate.

## 8. Implementation plan for the next session

### Phase 0 — capture real operator inputs

**Implemented 2026-07-11 10:36 +08.** Set
`GLM_IDX_FUSED_CAPTURE_DIR` and an explicit comma-separated
`GLM_IDX_FUSED_CAPTURE_LAYERS` list. Optional filters are
`GLM_IDX_FUSED_CAPTURE_LIVE_LENGTHS` and
`GLM_IDX_FUSED_CAPTURE_MAX_PER_LAYER` (default 2). The diagnostic requires
decode rows=1, the eager Torch score path, and outer segment graphs off. It writes
atomic fixtures through `exllamav3/util/glm_idx_fused_capture.py`; validate them
with:

```bash
python GLM/inspect_fused_indexer_capture.py <capture-dir> [--json summary.json]
```

Validated 64k generated-token fixtures live outside the repo at
`/home/remichu/logs/glm-fused-idx-capture-64k-gen-20260711`: layers 1, 30, and
50 at live lengths 65,537 and 65,538, covering both PRO 6000 cards and the RTX
5090. All six fixtures passed shape/dtype, saved-score/value consistency,
descending-reference, exact-2048 uniqueness, bounds, and top-k threshold gates.
Fixture writes synchronize and distort decode timing; never use a capture run as
a performance sample.

Add a default-off diagnostic that captures, for selected full-indexer layers and
decode tokens:

```text
q, k_cache[:T], wp, T, reference scores, reference top-2048 indices,
device name/capability, layer index, token position
```

Minimum fixtures:

- layer 1 on the first PRO 6000;
- one later layer on the second PRO 6000;
- layer 50 or 54 on the RTX 5090;
- at least two generated-token positions per layer;
- 32k and 64k/live-capacity cases if capture time permits.

One 64k FP32 K cache is about 32 MiB, so capture only the predeclared representative
layers/tokens. Do not dump all 21 layers for every token.

### Phase 1 — isolated SM120 operator

**2026-07-11 first attempt: KILLED and removed.** A bounded native-CUDA
prototype used 16 contiguous K-range CTAs, shared FP32 scoring, per-CTA radix
top-k packs, and a deterministic ascending-index final radix merge. It compiled
and ran random inputs after fixing a volatile shared radix-state bug, but a
65,536-row random call took about **10.8 ms/call**, versus roughly 0.18 ms/call
for the complete production Torch tail. Worse, the captured real layer-1 row at
T=65,537 hung in the selector; two orphaned diagnostics had to be terminated.
The code and binding were fully reverted and the production extension rebuilt.

Do not restore or tune that scalar-FMA/shared-K design. It misses the 37.5 us
savings requirement by orders of magnitude and fails the real-distribution
correctness gate. Any future Phase 1 attempt needs a materially different scoring
core—most plausibly a faithful b12x/CuTe cooperative implementation with proven
real-row progress—or should remain shelved. Phase 0 fixtures stay useful for such
a new design.

Build a default-off operator with a tentative contract like:

```text
glm_idx_score_topk_fused_sm120(
    q_f32, k_cache_f32, wp_f16, live_T_i32,
    out_indices_i32, out_values_f32,
    pack_values_f32, pack_indices_i32, merge_state_i32,
    topk=2048
)
```

Design requirements:

- decode only: rows=1, heads=32, dim=128, topk=2048;
- contiguous FP32 K loader;
- cooperative CTAs across the 64k row;
- Q and head weights staged once per CTA;
- FP32 dot products, ReLU, scaling, and head reduction;
- local exact selection and exact final merge;
- deterministic final ordering;
- fixed caller-owned scratch allocated before capture;
- no allocations, host reads, JIT, or workspace growth during replay;
- live device `T`, fixed capacity pointers;
- no change to prefill or indexer cache storage.

First compile/warm and benchmark on one PRO 6000. Only after correctness passes,
repeat the same operator gate on the second PRO and the 5090.

### Phase 2 — runtime dispatch

Add one explicit diagnostic env, for example:

```text
GLM_IDX_FUSED_SCORE_TOPK=1
```

Eligibility must require:

```text
seqlen == 1
full-indexer layer
q/k/wp exact supported dtypes and layouts
topk == 2048
actual tensor device capability == (12, 0)
```

Anything ineligible falls through to the current Torch implementation. Default stays
off until the complete promotion gate passes. The rollback is env-only.

Do not couple the first operator experiment to `GLM_DECODE_SEGMENT_GRAPH`. Validate
eager invocation first, while ensuring the operator itself passes graph replay tests.
Only a separately validated later step may use it inside the outer segment graph.

### Phase 3 — model gate

Run this phase only after the operator projects at least 0.6 ms/token savings.

1. Run the repository's required single fast-iterate check with both prefill and
   decode reported and coherent generation inspected.
2. Run the production 3.0bpw MUL1 64k comparison using the exact pinned placement,
   cache 65,792, prompt 65,536, chunk 2,048, 4 warm + 48 measured decode tokens,
   contiguous latent mirror, packed indexer, explicit decode BMM, sparse gather,
   prefill pipeline on/graph off/segment sync on, outer decode graph off.
3. Compare to the current clean reference `1590.8 prefill / 23.96 decode`.
4. Require coherent non-degenerate generation plus the per-token selection oracle.
5. If speed wins, run the longer objective R2/teacher gate before promotion.

Every benchmark must record both prefill and decode, TTFT, generated-text quality,
exact placement/device names, cache/prompt/chunk/warm/measured settings, and all sparse
flags in `GLM/experiment_result.md`.

## 9. Promotion and kill criteria

### Promote the operator to full-model testing only if

- exact real-row membership passes every fixture;
- bounds/uniqueness passes every replay;
- deterministic ordered replay passes;
- no graph allocation/state-reset issue exists;
- weighted projected saving is at least 0.6 ms/token.

### Promote to production only if

- full 64k prefill remains within normal variance and above the production target;
- decode beats 23.96 tok/s by a repeatable useful margin;
- generation is coherent and non-degenerate;
- selection oracle passes every timed token/layer;
- objective teacher/NLL quality gates pass;
- fallback behavior is verified on the 4090 and 3090 layers;
- the default-off env has a clean, tested rollback.

### Kill immediately if

- exact membership cannot be maintained on real score-boundary fixtures;
- deterministic ordering erases the speed advantage;
- the operator saves less than 0.6 ms/token projected across the 16 SM120 calls;
- fixed-address graph replay requires per-token allocation or host synchronization;
- full-model generation produces OOB indices, repeats, NULs, or coherence loss.

Do not respond to a failed gate by quantizing the index cache, relaxing exact
membership, restoring cross-token index reuse, or launching a configuration sweep.

## 10. Possible later SM89/SM86 phase

The first version intentionally leaves five calls/token unfused. If SM120 fusion is
promoted, profile the remaining fallback calls before writing a portable kernel.

Proceed only if their measured residual can independently save at least about
0.2-0.3 ms/token. Candidate choices, in order:

1. port the same exact selection design to portable native CUDA for SM89/SM86;
2. retain Torch Q.K but fuse weighted head reduction + exact deterministic selection;
3. leave the fallback permanently unfused if neither clears its own kill threshold.

Do not make SM89/SM86 support a prerequisite for the SM120 experiment. A mixed fused
and unfused pipeline is valid because every full-indexer layer produces the same
`int32 [1,2048]` selection contract before its local sparse attention consumes it;
no selected-index tensor crosses the GPU segment boundary.

## 11. Sources to read before implementation

- `GLM/README.md`
- `GLM/EXPERT_STRATEGY_REVIEW_64K_2026-07-11.md`
- `GLM/HANDOVER_HETEROGENEOUS_INDEXER_TOPK_2026-07-10.md`
- `GLM/HETEROGENEOUS_INDEXER_TOPK_BACKENDS_2026-07-10.md`
- `GLM/INDEXER_TOPK_ORACLE_2026-07-10.md`
- `GLM/QUALITY_GATE_R2_2026-07-10.md`
- `GLM/experiment_result.md`, especially the 2026-07-11 01:44 profile and
  09:53 TileLang/vLLM gate
- `exllamav3/modules/mla.py`, `_glm_indexer_forward`
- `exllamav3/exllamav3_ext/glm_idx.cu/.cuh`
- b12x `attention/indexer/fused_indexer.py`
- TileLang `dsa_sparse_finetune/indexer_topk_reducesum.py` as a reference only

## 12. New-session starting checklist

1. Confirm the worktree and current commit; preserve unrelated dirty files.
2. Re-read the sources in Section 11.
3. Confirm the production baseline script still has custom score/top-k and outer
   decode graph off.
4. Implement only Phase 0 capture first.
5. Record every capture/correctness/latency run in `GLM/experiment_result.md`.
6. Use tmux and logs for model loads, extension builds, and all long-running tests.
7. Commit each completed, validated phase before proceeding.
