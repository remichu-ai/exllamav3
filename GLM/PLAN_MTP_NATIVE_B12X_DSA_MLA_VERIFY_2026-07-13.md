# Plan — Native b12x DSA + MLA verifier for GLM-5.2 MTP

**Date:** 2026-07-13 +08

**Status:** completed preflight; NO-GO (2026-07-13 01:07 +08)

**Production target:** GLM-5.2 3.0bpw MUL1, sparse 32k, single-user D3/S=4

**Primary objective:** reduce the eager D3 verifier from `106.5 ms/window` to
`<= 96 ms/window` without losing acceptance quality or coherent generation

**Outcome:** closed before runtime integration. Production-shaped SM120 API
probes disproved the required speed premise. Native multirow decode MLA matched
prefill MLA (`min cosine 0.999996`, `max_abs 0.000061`) but saved only
`0.0025 ms/call`, projecting to about `0.14 ms/window` over 56 SM120 layers,
far below Gate A2's `4 ms`. The fused paged FP8 indexer was slower even before
charging Q/K quantization and mirror-cache writes (`0.1743` vs `0.0928 ms/call`)
and its synthetic production-shape BF16-selector overlap was only
`96.63%` median / `96.48%` minimum. This fails both B1's initial quality bar and
B2's speed requirement. The combined projection is a slowdown, so no real-tensor
capture, runtime branch, 4k safety gate, 32k full-model gate, or 64k run was
performed. Per section 12, all experimental runtime/cache/flag changes were
removed; only reusable component probes and results remain.

**Reopen justification:** this is a materially new verifier-forward lever. It uses
b12x's native multirow GLM decode MLA and fused paged DSA indexer; it is not more
coverage tuning of the exact-but-slower full-segment verifier graph.

---

## 0. Executive decision

Proceed with one bounded **eager-native hybrid verifier** experiment.

Do not begin with another CUDA graph. The completed full-segment S=4 graph was exact,
but the decisive 32k run regressed from eager `106.5` to `110.9 ms/window`. The new
candidate must first beat the current eager verifier through cheaper native kernels.

The candidate has two separable parts:

1. replace S=4 b12x `run_unified_prefill` MLA with b12x's native multirow
   `run_unified_decode` on SM120 layers;
2. replace the ExLlama BF16/custom score+top-k tail with b12x's fused paged FP8 DSA
   indexer on SM120 full-indexer layers.

Keep the current paths on SM89/SM86. This is necessarily a hybrid implementation on
the present rig.

The continuation threshold is deliberately high. At the last measured acceptance
length `T=2.865`:

| target | required verifier window | saving from 106.5 ms |
|---|---:|---:|
| current result, 26.91 tok/s | 106.5 ms | — |
| 30 tok/s | 95.5 ms | 11.0 ms |
| 35 tok/s | 81.9 ms | 24.6 ms |
| 40 tok/s | 71.6 ms | 34.9 ms |

The realistic first target is approximately 30 tok/s. Do not use the homogeneous
SGLang TP8 result as the performance bar for this mixed layer-split machine.

---

## 1. Assumptions and non-goals

### Assumptions

- Target model:
  `/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1`.
- Draft overlay:
  `/mnt/nvme2n1/gallama2/models/GLM-5.2-MTP-exl3-3.0bpw-mul1-fp16-fusion`.
- Exact placement:
  `GLM/glm5_2_placement_8gpu_3bpw_64k.yaml`, physical mask
  `0,6,7,2,1,3,4,5`, layer split `26/24/6/5/4/4/4/5`, epilog on cuda:0.
- The first three logical devices are SM120: two RTX PRO 6000 cards plus the RTX
  5090. They hold layers 0-55, or 56/78 transformer layers.
- Those layers contain 16/21 full indexers. The remaining 22 transformer layers and
  5 full indexers run on the RTX 4090/3090 tail.
- D3/S=4 remains the first shape because it is the measured 32k sweet spot when
  `EXL_BSM_F_THRESHOLD=5` keeps MoE on grouped small-row GEMV.
- The current grouped verifier MoE, cached speculative rewinds, FP16-fusion draft,
  and full/shared `21/57` indexer schedule remain unchanged.

### Non-goals

- Do not restore or tune `GLM_MTP_FULL_SEGMENT_VERIFY_GRAPH`.
- Do not add expert parallelism or pure TP as part of this experiment.
- Do not optimize dense-only attention.
- Do not alter the prompt-prefill path.
- Do not retrain or requantize the draft head.
- Do not write SM86/SM89 b12x-equivalent kernels in the first pass.
- Do not run 64k until the 32k native eager gate wins.
- Do not patch b12x kernels before proving that the existing public APIs are
  insufficient or slower on captured real GLM tensors.

---

## 2. What already exists

### b12x MLA

Local source revision at plan creation: b12x `97b3d64`.

`b12x.attention.mla.kernel.run_unified_decode` already accepts:

- GLM query head dimension `576`;
- `q_all` shaped `[rows, heads, 576]`;
- one top-k index row per query row;
- mixed per-row top-k lengths;
- GLM FP8 packed cache rows of 656 bytes;
- multirow test coverage for rows `1`, `4`, and `16`.

The ExLlama S=1 b12x plan is currently allocated with `max_q_rows=1`, while S>1
target verify routes through `run_unified_prefill`. Widening a separate verifier plan
to four rows does not require a new attention kernel.

Relevant sources:

- `/mnt/nvme2n1/gallama2/minimaxm3/b12x/b12x/attention/mla/kernel.py`
- `/mnt/nvme2n1/gallama2/minimaxm3/b12x/b12x/integration/sparse_mla_scratch.py`
- `/mnt/nvme2n1/gallama2/minimaxm3/b12x/tests/test_attention_mla_sm120.py`
- `exllamav3/modules/mla.py::_ensure_b12x_decode_plan`
- `exllamav3/modules/mla.py::forward_cache_latent_b12x_extend`

### b12x DSA indexer

The local b12x indexer has a fused paged score+top-k route:

- FP8 Q shaped `[rows, index_heads, 128]` plus FP32 head weights;
- paged FP8 index-K cache plus per-token scales;
- per-row page tables and sequence lengths;
- top-k 2048 output without a full `[rows, context]` logits allocation;
- fixed-capacity scratch suitable for serving;
- a measured GLM policy selecting `paged_fused` through rows 16.

Relevant sources:

- `/mnt/nvme2n1/gallama2/minimaxm3/b12x/b12x/attention/indexer/paged.py`
- `/mnt/nvme2n1/gallama2/minimaxm3/b12x/b12x/attention/indexer/fused_indexer.py`
- `/mnt/nvme2n1/gallama2/minimaxm3/b12x/b12x/attention/indexer/scratch.py`
- `/mnt/nvme2n1/gallama2/minimaxm3/b12x/tests/test_compressed_scratch_bindings.py`

### Important SGLang clarification

The published `voipmonitor/sglang:cu130` GLM command uses FlashInfer attention and
b12x for FP4 dense GEMM/MoE. That result is evidence for complete fixed-shape MTP
execution on homogeneous SM120 hardware, but it is not evidence that its reported
speed came from b12x sparse DSA attention. Our candidate instead uses native sparse
b12x primitives that are already present in the local b12x checkout.

---

## 3. Candidate architecture

### SM120 transformer layers 0-55

For each S=4 target-verification window:

1. project the four indexer Q rows, index-K rows, and head weights using the existing
   EXL3 linears;
2. quantize/store the index-K rows in a b12x-compatible paged FP8 mirror cache;
3. at each full-indexer layer, run b12x fused paged score+top-k once for all four
   rows;
4. publish the four top-k rows through the existing full/shared indexer mechanism;
5. run b12x multirow decode MLA with `q=[4,H,576]`,
   `indices=[4,2048]`, and `active=[4]`;
6. keep the existing V decompression, quantized `o_proj`, grouped S-row MoE, cache
   writes, and speculative rewind logic.

### SM89/SM86 transformer layers 56-77

Retain the width-independent ExLlama S-row score/top-k and BF16 gathered MLA path.
No behavior change is allowed on these devices during the first implementation.

### Index sharing

- A full-indexer layer computes fresh top-k for all S rows.
- Following shared-indexer layers reuse only that forward's selection.
- Never restore cross-token stale-selection amortization.
- Cross-device selection transfers continue through the existing ordered staging
  path.
- b12x must return logical token positions for the existing contiguous b12x cache;
  do not enable physical-slot output in the first implementation.

### Cache policy

Prototype with a separate FP8 index-K mirror on SM120 full-indexer layers. This keeps
the experiment isolated from the production BF16/paged indexer cache and makes
rollback trivial.

Only remove the duplicate cache after correctness and speed promotion. The mirror's
allocation must be included in VRAM reporting.

---

## 4. Experiment flags and code boundaries

Use default-off, target-verify-only flags:

```text
GLM_MTP_NATIVE_B12X_VERIFY=1          # master
GLM_MTP_NATIVE_B12X_MLA=1             # MLA component
GLM_MTP_NATIVE_B12X_INDEXER=1         # DSA component
```

The master must not affect:

- non-MTP decode;
- draft-only-verify production mode;
- prompt prefill;
- S=1 target decode;
- S values other than the explicitly supported verifier bucket;
- non-SM120 devices.

The component flags are required for clean `MLA-only`, `indexer-only`, and combined
A/Bs. Do not add more policy flags unless a measured ambiguity requires one.

Primary ExLlama code surface:

- `exllamav3/modules/mla.py`
  - separate b12x verifier scratch plan and four-row buffers;
  - multirow decode-MLA call;
  - b12x indexer cache, quantization, scratch, and dispatch;
  - full/shared top-k publication;
  - device/capability gates and rollback.
- `exllamav3/cache/`
  - only if the existing cache interface cannot expose the required FP8 index-K
    mirror safely.
- `GLM/bench_step3_decode_vs_ctx.py`
  - component/backend reporting and verifier-window timing only if current output
    is insufficient.

New diagnostic scripts should live under `GLM/`:

- `GLM/probe_mtp_b12x_native_mla_s4.py`
- `GLM/probe_mtp_b12x_native_indexer_s4.py`
- `GLM/run_mtp_b12x_native_verify_32k.sh`

Prefer adapting an existing capture/probe harness over duplicating model-loading
logic.

---

## 5. Phase 0 — Lock source and capture real tensors

### Work

1. Record ExLlama, b12x, CUDA, PyTorch, and GPU revisions in the experiment log.
2. Confirm b12x imports from
   `/mnt/nvme2n1/gallama2/minimaxm3/b12x`, not another installed wheel.
3. Capture real S=4 inputs from one representative SM120 full-indexer layer at 32k:
   - projected indexer Q and head weights;
   - live paged index-K rows/page table/lengths;
   - MLA Q;
   - b12x packed latent cache;
   - ordered current top-k rows;
   - current attention output before V decompression.
4. Capture one shared-indexer layer and one SM86 tail full-indexer layer for boundary
   checks. The tail remains reference-only.

### Gate 0

- Shapes are exactly S=4, index heads 32, index head dim 128, MLA head dim 576,
  and top-k 2048.
- All four rows have correct causal live lengths.
- Replaying the captured tensors through the current implementation reproduces the
  saved current outputs.
- No model code has changed yet.

If this gate fails, fix the capture harness; do not implement against synthetic
tensors.

---

## 6. Phase 1 — Native multirow b12x decode MLA only

### Implementation

1. Add a separate verifier plan keyed by device and row capacity:
   - `max_q_rows=4`;
   - `max_batch=4`;
   - width 2048;
   - static Q `[4,H,576]`;
   - static indices `[4,2048]`;
   - static active lengths `[4]`;
   - output `[4,H,512]`.
2. Call `run_unified_decode` directly for S=4 target verify on SM120.
3. Let b12x's wave-balanced split planner choose the split count initially. Do not
   inherit the S=1 `forced_num_splits=1` without measurement.
4. Reuse the existing selected indices and packed latent cache so only the MLA kernel
   changes.
5. Keep the existing V decompression and `o_proj` tail unchanged.

### Correctness gate A1

On captured real tensors, compare native decode MLA with current b12x prefill MLA:

- all outputs finite;
- cosine `>= 0.9995` per row and overall;
- maximum absolute difference `<= 0.03` before V decompression;
- no row attends past its causal live length;
- poisoned inactive index slots do not affect output;
- mixed active lengths reproduce four independent one-row decode calls within the
  same FP8 tolerance.

Then run the existing S=4 cache/rewind fixture with MLA-only enabled. Require no OOB,
stale rows, cache-length mismatch, or generation degeneration.

### Diagnostic speed gate A2

Measure current prefill MLA versus native decode MLA on the same captured 32k tensors,
including required scratch binding and output production. Component latency is a
diagnostic, not an end-to-end speed claim.

Continue if the projection across the 56 SM120 layer invocations saves at least
`4 ms/window`, or if the native API removes a clearly measurable allocation/dispatch
cost needed by Phase 2. Otherwise stop the MLA substitution and test the native
indexer independently.

Do not report a production speed result until the later full-model run reports both
prefill and decode.

---

## 7. Phase 2 — Native b12x fused paged DSA indexer only

### Implementation

1. Allocate a fixed-capacity b12x FP8 paged index-K mirror for each SM120 full-indexer
   layer.
2. Quantize and write new index-K rows during prefill/decode/verify while retaining the
   current BF16 cache for rollback and oracle comparison.
3. Quantize the four projected index-Q rows to b12x's FP8 contract.
4. Build fixed S=4 paged metadata:
   - four-row logical page table;
   - per-row causal sequence lengths;
   - `output_physical_slots=False`;
   - top-k 2048;
   - `paged_fused` scratch route.
5. Run `index_topk_fp8` or the narrow public fused-paged entrypoint selected by the
   b12x integration layer. Do not call private kernel builders directly unless the
   public API cannot express the verified contract.
6. Publish ordered logical indices through the existing full/shared schedule.

### Correctness gate B1

Because b12x quantizes index Q/K to FP8, exact equality to the current BF16 indexer is
not expected. Gate in three layers:

1. **Native oracle:** b12x fused output must match the b12x FP8 reference scorer/top-k
   for the same quantized inputs.
2. **Current-path comparison:** record per-row set overlap, ordered overlap, selected
   score differences, threshold margins, and downstream sparse-attention output
   cosine against the current BF16 selector. Predeclare the initial continuation bar
   as median set overlap `>= 99%`, minimum row overlap `>= 97%`, and no large-margin
   candidate displacement. If real score margins show that this bar is inappropriate,
   document the evidence before changing it.
3. **State safety:** mixed advances `4,1,3,2,4,2,1,3` must preserve correct index-K
   cache rows, logical lengths, page mappings, and full/shared publication after every
   rewind.

Repeat on at least two real full-indexer layers on different SM120 devices. A
single lucky layer is insufficient.

### Diagnostic speed gate B2

Measure the complete indexer tail from projected Q/K/weights through ordered top-k,
including quantization, paged cache write, metadata use, and publication. Compare with
the current width-independent S-row score+top-k on the same real tensors.

Continue to combined integration only if:

- native indexer is faster after including quantization/cache overhead; and
- combined MLA+indexer projection is at least `8 ms/window`, with a credible path to
  the `11 ms` end-to-end target.

If the fused indexer loses or fails quality, retain the current indexer and evaluate
MLA-only end to end only when A2 projected a useful win.

---

## 8. Phase 3 — Combined eager hybrid verifier

### Integration

Enable both native components only for:

- target generic verify;
- D3/S=4;
- SM120 devices;
- sparse context at or above the configured gather threshold.

Keep:

- `EXL_BSM_F_THRESHOLD=5`;
- grouped small-S verifier MoE;
- `EXL3_INT8_GEMV=1`;
- cached rewinds and fast accept;
- FP16-fusion draft overlay;
- current non-SM120 fallback;
- verifier graphs off.

Do not graph the candidate. The native kernels must win eagerly first.

### 4k safety gate C

Use one target prefill and identical cache/state snapshots to compare:

1. current eager S=4 verifier;
2. native-MLA only;
3. native-indexer only;
4. combined native verifier.

This is a correctness/localization gate, not four production benchmarks.

Check:

- all S logits and exported hidden rows;
- all 78 layer boundaries for finite/bounded deltas;
- ordered and set top-k at all 21 full indexers;
- latent, indexer, and b12x cache rows;
- mixed accept/rewind schedule;
- poisoned rejected rows;
- no stale cross-request/page-table pointers;
- coherent short greedy continuation.

The 22 non-SM120 layers must remain identical to the current implementation given the
same incoming hidden state and selected indices. Native SM120 deltas follow the FP8
policy rather than an impossible bit-exact gate.

Stop on any repeatable degeneration, large-margin top-k loss, cache corruption, OOB,
device assert, or rewind mismatch.

---

## 9. Phase 4 — Decisive 32k fast gate

### Configuration

Run in tmux with a persistent log. Use:

- exact production target/draft/placement above;
- `CUDA_VISIBLE_DEVICES=0,6,7,2,1,3,4,5`;
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`;
- FP16 target/draft cache size at least 33,280;
- natural WikiText prompt length 32,768;
- max chunk 2,048;
- 4 warm tokens + 256 requested measured tokens;
- sparse threshold 32,768;
- D3/S=4;
- `EXL_BSM_F_THRESHOLD=5`;
- full verifier graph off;
- debug/profiling hooks off.

Compare the single combined native candidate against the current eager D3 verifier in
the same process/configuration. The harness may also print its normal non-MTP control,
but do not add extra backend variants.

Record for every arm:

- prefill tok/s and TTFT;
- decode tok/s with warmup excluded;
- accepted length `T`, p1/p2/p3, and conditional acceptance;
- derived verifier ms/window;
- prompt length, chunk, cache, warm/measured counts;
- per-device placement and GPU names;
- generated text quality, unique-token count, and max run;
- peak VRAM, including the FP8 index-K mirror.

### Gate D

Continue only if all are true:

- coherent, non-degenerate generation;
- native verifier window `<= 96 ms`;
- at least `10%` lower window cost than the same-session current eager verifier;
- decode throughput at least `5%` above current eager after accounting for acceptance;
- prefill throughput no worse than `3%` unless the difference is demonstrated as
  run-to-run noise;
- no new OOM or cache-capacity regression at 32k.

Permanent stop for this route if the combined native path remains `>= 103 ms/window`
or is slower than the current eager verifier after one clean rerun. Do not compensate
for a kernel loss with another verifier graph.

---

## 10. Phase 5 — Confirmation and possible promotion

Only after Gate D passes:

1. run three fresh-process 32k natural-text comparisons;
2. run three fresh-process 32k local-Python comparisons;
3. compare medians for prefill, TTFT, decode, T, and ms/window;
4. require coherent output in all six native streams;
5. test two consecutive requests to catch graph/cache/page-table lifetime issues even
   though the verifier itself remains eager;
6. remove the duplicate BF16 index-K cache only as a separate measured memory change.

Promotion requires median native decode improvement `>= 5%` over current eager MTP and
no material prefill/quality regression.

After 32k promotion, run one 64k production-like native candidate versus the current
64k production control. It must report both prefill and decode and must beat the
promoted non-MTP bar, not merely an older eager control. If 64k prefill still requires
an incompatible MTP pipeline/graph memory shape, keep the feature 32k-only.

---

## 11. Graph policy after a native win

This plan contains no graph phase.

If eager native passes promotion and profiling shows remaining b12x Python/CuTeDSL
dispatch overhead, write a new narrowly scoped plan. The only graph worth reconsidering
would capture a proven native indexer/MLA call sequence with fixed S=4 buffers. It must
not restore the killed full-segment graph or partial-device allowlist tuning.

The prerequisite for any graph reopening is an eager native margin of at least 10%, so
graph work cannot erase the underlying win.

---

## 12. Failure handling and rollback

- Every new runtime path is default-off.
- MLA and indexer components remain independently switchable until promotion.
- No production S=1 or prompt-prefill behavior changes under flags-off testing.
- If only MLA wins, retain an MLA-only candidate and remove unused native-indexer code.
- If only indexer wins, retain an indexer-only candidate and keep current gathered MLA.
- If neither contributes the projected saving, remove both runtime branches and preserve
  only reusable probes/results.
- Do not leave unused scratch, duplicate cache, imports, or environment flags after a
  NO-GO cleanup.

---

## 13. Experiment discipline

- Run all model loads, GPU probes, and benchmarks in named tmux sessions with logs under
  `/home/remichu/logs/`.
- Update `GLM/experiment_result.md` after every probe, correctness gate, or benchmark.
- Every full-model performance result must include both prefill and decode plus generation
  quality.
- Use the exact pinned placement for every reference comparison.
- Commit each completed phase after its tests and documented result.
- Do not commit unrelated dirty-tree files.
- Use one fast-iterate candidate per full-model speed run; component matrices belong only
  in captured-tensor diagnostics.

Suggested session/log names:

```text
glm-mtp-native-capture32k
glm-mtp-native-mla-s4
glm-mtp-native-indexer-s4
glm-mtp-native-safety4k
glm-mtp-native-gate32k
```

---

## 14. Immediate next action

Start Phase 0 only:

1. write the real-tensor capture probe;
2. capture one S=4 window from a representative SM120 full-indexer layer at 32k;
3. replay the current path from the artifact;
4. record revisions, shapes, and replay correctness;
5. stop before modifying runtime dispatch.

After Gate 0 passes, implement Phase 1 MLA-only. This ordering prevents a large combined
change from hiding whether the actual speed lever is native MLA, native DSA, both, or
neither.
