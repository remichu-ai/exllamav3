# Plan — RedHatAI GLM-5.2 DSpark in ExLlamaV3

**Date:** 2026-07-13

**Status:** Phases 0-4 PASS; Phase 5 completed **NO-GO**; Phases 6-7 skipped.
The exact 32k gate measured target-only `368.2 prefill / 20.72 decode tok/s`
versus fixed-D7 DSpark `370.5 / 7.90` (`-61.9%`), with p1 `0.017`, p2..p7
zero, and `T=1.017`. An 8k control reproduced the collapse (`23.88 -> 8.26`,
`-65.4%`, T `1.034`). A separate raw-backbone comparison against pinned native
Speculators BF16 matched all seven proposals exactly at both 256 and 8,192
tokens, ruling out the ExL/vLLM port semantics as the cause. Retain the
implementation and artifact, but do not build a confidence policy or run a
dynamic A/B for this checkpoint/production-target pairing.

**Target:** production GLM-5.2 3.0bpw MUL1 with sparse/high-context decode

**Draft checkpoint:** `RedHatAI/GLM-5.2-speculator.dspark`

**Final decision:** production 3.0bpw target + RedHatAI FP8-trained DSpark is
closed NO-GO. Reopen only for a checkpoint trained against this production
target, or a materially closer target representation.

## 1. Outcome and scope

Implement DSpark as a small extension of ExLlamaV3's existing DFlash block
drafter. Do not create a second verifier, cache-rewind path, or speculative
generator loop.

The existing DFlash implementation already provides the expensive and risky
parts that DSpark shares:

- five target hidden-state exports;
- target-state projection and draft K/V population;
- one non-causal Qwen3-style block forward;
- paged draft K/V updates after partial acceptance;
- GLM's explicit decode-like multi-row target verifier;
- target/draft cache rewind and accepted-prefix publication;
- acceptance counters and the 32k prefill+decode+quality benchmark path.

The initial DSpark port adds:

1. Speculators-format config parsing and architecture registration;
2. the checkpoint's block-8 input layout;
3. the rank-256 Markov head and left-to-right greedy sampling over seven
   proposals;
4. the checkpoint confidence head, evaluated from the same hidden state and
   previous-token Markov embedding used for each proposal;
5. confidence-aware suffix cropping, calibrated against the local EXL3 target
   and measured verifier costs before it is allowed to choose runtime depth;
6. a validated target-layer export map;
7. a DSpark-specific load/quantization/benchmark entry point.

The confidence head is part of the initial implementation, not a weight kept
for hypothetical later work. Load and execute it in BF16 from the first BF16
reference run. Bring-up starts in **shadow mode**: compute and record confidence
while still verifying all seven proposals. After calibration, **dynamic mode**
uses confidence to crop only the low-value suffix. Target verification remains
the correctness authority, so confidence can change performance but must never
allow an unverified token to be emitted.

## 2. Artifact status and immutable identity

The checkpoint is already fully downloaded. A Hugging Face dry run against the
existing local directory reported every repository file as cached, so no new
download was started.

- local path:
  `/mnt/nvme2n1/gallama2/models/GLM-5.2-speculator.dspark`
- Hugging Face revision recorded by local metadata:
  `a278cc09c65def2b23cabb6d2273d911a811135e`
- files: `.gitattributes`, `README.md`, `config.json`, `config.py`,
  `model.safetensors`
- `model.safetensors`: `7,614,140,882` bytes
- SHA-256:
  `f37949296ef25ea6549dbb81d3d3f4f5084a70358d26bd16a10ef42fa328311c`
- safetensors metadata opens successfully: 64 tensors,
  3,807,067,009 BF16 parameters

Checkpoint contract:

| field | value |
|---|---:|
| architecture | `DSparkDraftModel` |
| draft backbone | 5 Qwen3 full-attention layers |
| hidden / MLP | 6144 / 12288 |
| Q/K/V heads | 64 / 64 / 64 |
| head dimension | 64 |
| block size | 8 rows |
| proposals | 7 tokens |
| mask token | 154856 |
| target auxiliary IDs | `[8, 23, 39, 55, 70]` |
| vocabulary | 154880, full target vocabulary |
| Markov head | vanilla, rank 256 |
| confidence head | enabled, consumes 6144 + 256 features |

The source contains standalone `embed_tokens.weight` and `lm_head.weight`, each
with 951,582,720 parameters. The independently required backbone, projection,
norm, Markov, and confidence tensors contain 1,903,901,569 parameters. Do not
silently decide whether to retain or borrow the duplicate embedding/head during
implementation; use the staged decision in Phase 2.

## 3. Pinned local references

### Official Speculators — confidence semantics reference

Official repository: `https://github.com/vllm-project/speculators`, pinned at
`6030a44f2f25c53c031d82caa46631311c1a920a`. The source-review clone for this
plan is `/tmp/speculators-dspark-reference`; recreate it at that exact commit if
the temporary directory is gone when implementation begins.

The implementation must follow these upstream definitions rather than infer a
meaning from the tensor name:

- `src/speculators/models/dspark/model_definitions.py`
  - `ConfidenceHead` is one linear projection to a scalar raw logit.
- `src/speculators/models/dspark/core.py`
  - with `confidence_head_with_markov=True`, its input order is exactly
    `[draft_hidden, previous_token_markov_embedding]`, or 6144 + 256 features;
  - the previous-token embedding is the same feature used by the Markov head.
- `src/speculators/models/dspark/metrics.py`
  - `sigmoid(confidence_logit)` is trained against the analytical per-position
    acceptance probability `sum_v min(draft_p[v], target_p[v])`, equivalently
    `1 - total_variation_distance(draft_p, target_p)`;
  - cumulative products model the probability of reaching later positions in
    an accepted prefix and are the relevant quantity for dynamic depth.

Training uses ground-truth prior block tokens. Autoregressive inference must
instead use the actual recurrence: the anchor for proposal 1 and the sampled
proposal `i-1` for proposal `i`. That rule applies to both Markov bias and the
confidence feature. A teacher-forced or independently vectorized confidence
path would be semantically wrong.

### vLLM — DSpark behavior reference

Local tree:
`/mnt/nvme2n1/gallama2/minimaxm3/vllm` at
`bec0a4ede621bc9f1ec7be39b79ed2e286da4ca1`.

Read these files before coding:

- `vllm/transformers_utils/configs/speculators/algos.py`
  - maps raw Speculators DSpark config to Qwen3 DSpark runtime fields;
  - marks this checkpoint as a bonus-anchor `1 + N` layout;
  - maps auxiliary IDs to the target-layer convention.
- `vllm/model_executor/models/qwen3_dflash.py`
  - five-layer Qwen3 backbone;
  - fused target-context K/V projection and insertion;
  - non-causal query-block attention;
  - target hidden-state concatenation and `fc` projection.
- `vllm/model_executor/models/qwen3_dspark.py`
  - rank-256 Markov embedding/projection;
  - checkpoint weight-name mapping;
  - checkpoint-owned embedding/lm-head behavior;
  - confidence weights intentionally skipped by this sibling inference port;
    this is not the design for the ExLlamaV3 port.
- `vllm/v1/worker/gpu/spec_decode/dspark/speculator.py`
  - bonus-anchor versus anchor-as-first layout;
  - one parallel backbone pass followed by seven sequential Markov samples;
  - `previous token -> markov_w1 lookup -> markov_w2 vocab bias` recurrence.
- `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py`
  - context/query cache preparation and full-graph boundaries inherited by
    DSpark.
- `vllm/config/speculative.py`
  - method detection, fixed block restrictions, and draft-TP constraints.

For this RedHatAI Speculators checkpoint, vLLM uses eight query rows: the current
target token is the bonus anchor at row 0, and rows 1–7 are mask-token query
rows. It samples exactly rows 1–7. At each sampled row it adds a bias determined
by the anchor or previously sampled token before choosing the next token.

### SGLang — DFlash backbone/runtime reference

Local tree:
`/mnt/nvme2n1/gallama2/minimaxm3/sglang` at
`65abb2384271d897def9d8aaf529b578bd22e63c`.

This tree currently has DFlash, not a DSpark Markov/confidence extension. Use it
only for the common block-drafting mechanics:

- `python/sglang/srt/models/dflash.py`
  - Qwen3 draft attention/MLP, target-state projection, and final norm;
  - non-causal full-attention query block;
  - target embedding/lm-head reuse rather than duplicated standalone weights.
- `python/sglang/srt/speculative/dflash_worker_v2.py`
  - anchor + mask block preparation;
  - verify-block cache allocation;
  - draft K/V population and accepted-prefix updates.
- `python/sglang/srt/speculative/dflash_info_v2.py`
  - fixed verify-block accounting and request-state lifecycle.
- `python/sglang/srt/speculative/dflash_utils.py`
  - config validation, layer-ID handling, acceptance, and draft-cache budgeting.

Do not infer DSpark's Markov sampling from SGLang; vLLM is the local reference
for that part.

### Current ExLlamaV3 base

Planning code state: `fa343bf0775031f5d663040f390b451baef70d09`.

- `exllamav3/architecture/dflash.py`
- `exllamav3/modules/arch_specific/dflash.py`
- `exllamav3/generator/generator.py`
- `tests/test_glm_dflash_verify.py`
- `GLM/bench_step3_decode_vs_ctx.py`
- `GLM/PLAN_DFLASH_SPECULATIVE_SPEED_2026-07-11.md`
- `GLM/RECOMMENDATION_DSPARK_VS_DFLASH_2026-07-13.md`

The DSpark work must preserve the existing DFlash and production MTP paths.

## 4. Required semantic mapping

### 4.1 Target hidden-state taps

The checkpoint lists auxiliary hidden-state IDs `[8, 23, 39, 55, 70]`.
Speculators/vLLM treats these as inputs to those target blocks, which are the
post-block outputs of GLM layers:

```text
Speculators auxiliary ID:  8  23  39  55  70
ExL post-block export ID:   7  22  38  54  69
```

This differs from the old UCloud DFlash checkpoint, whose already-normalized
`dflash_config.target_layer_ids` are used directly by ExLlamaV3. Do not copy the
old `[1, 20, 38, 56, 75]` map, and do not export `[8, 23, 39, 55, 70]` without a
reference check.

The expected ExL mapping is `[id - 1 for id in aux_hidden_state_layer_ids]`
because `TransformerBlock.export_state_layers` captures a block's output,
whereas vLLM captures `hidden_states + residual` before entering the named
block. Phase 1 must prove this on a fixed fixture before quantization.

### 4.2 Draft input and attention

- Input block: `[anchor, mask, mask, mask, mask, mask, mask, mask]`.
- Absolute positions: `prefix_end .. prefix_end + 7`.
- All eight query rows use non-causal attention within the draft block.
- Context K/V comes from the projected five target snapshots, exactly as in
  DFlash.
- The proposal rows are 1–7. Row 0 is never returned as a draft proposal.

### 4.3 Sequential Markov sampling

For greedy sampling and batch size `B`, use:

```text
base_logits = lm_head(block_hidden[:, 1:8, :])       # [B, 7, V]
prev = anchor_token_ids                              # [B]

for position in 0..6:
    markov_embed = markov_w1[prev]                   # [B, 256]
    markov_bias = markov_embed @ markov_w2.T         # [B, V]
    proposal = argmax(base_logits[:, position] + markov_bias)
    confidence_logit = confidence_head(
        concat(block_hidden[:, position + 1], markov_embed)
    )                                                # [B]
    prev = proposal
```

Checkpoint tensor orientations are:

- `markov_head.markov_w1.weight`: `[154880, 256]`
- `markov_head.markov_w2.weight`: `[154880, 256]`

Do not sample all seven positions independently. That would reduce DSpark back
to DFlash-like sampling and invalidate its reported acceptance.

### 4.4 Confidence output and dynamic depth

Compute confidence in FP32 after the BF16 linear projection:

```text
p_i = sigmoid(confidence_logit_i.float())            # conditional accept prob
q_i = product(p_1 .. p_i)                            # accepted-prefix reach prob
```

Return proposals and confidence explicitly from the draft model. A small result
container is sufficient:

```text
DSparkDraftResult:
    tokens:      int64   [B, 7]
    confidence:  float32 [B, 7]
    lengths:     int32   [B]
```

Do not put confidence in mutable model-side state or a generator side channel;
that risks stale values across requests. Runtime depth `K` means verifying the
contiguous prefix `tokens[:, :K]`. Never drop a middle proposal, reorder
proposals, or emit a token based on confidence alone.

The production policy is cost-aware rather than a guessed global threshold.
Measure verifier-window costs `V(S)` for `S=2..8` in the same production-shaped
32k session and the healthy baseline cost per emitted token `C_base`. Proposal
`i` is worth approximately `q_i * C_base`; its marginal verifier cost is
`V(i + 1) - V(i)`. Record that comparison for interpretability, then evaluate
every `K=1..7` and select the contiguous prefix with the best predicted emitted
tokens per measured total cost. Use a recorded safety margin before enabling a
longer window. The draft forward is already paid for all seven positions, so
treat its cost as fixed when comparing `K` within a window.

Initial bounds are `1 <= K <= 7` so the existing verifier always has at least
one proposal. A later measured optimization may allow `K=0`, but it is not
needed for bring-up. For batch size greater than one, initially fall back to
fixed depth seven rather than coupling requests through a shared minimum depth;
grouping requests by selected `K` is a later optimization.

Runtime modes:

- `fixed`: verify all seven proposals; confidence may be disabled only as a
  diagnostic control;
- `shadow`: compute/log confidence and, once a candidate policy exists, the
  depth it would choose, but still verify all seven;
- `dynamic`: suffix-crop using a frozen calibration policy, then verify the
  selected prefix.

`shadow` is the bring-up default. `dynamic` must refuse to start without a
policy artifact containing source/target hashes, code commit, measured cost
curve, calibration metrics, and safety margin. This prevents an arbitrary
threshold calibrated for FP8 from silently controlling an EXL3 target.

## 5. Proposed code shape

Keep the change isolated and reuse DFlash classes where behavior is identical.

### New files

1. `exllamav3/architecture/dspark.py`
   - `DSparkConfig`
   - `DSparkModel`
2. `exllamav3/modules/arch_specific/dspark.py`
   - the smallest DSpark-specific input/output modules needed for the checkpoint
     embedding/lm-head, Markov recurrence, BF16 confidence projection, and
     explicit draft result
3. `tests/test_dspark.py`
   - config, mapping, block layout, Markov recurrence, confidence, dynamic-depth,
     and sampling tests
4. `GLM/probe_dspark_reference.py`
   - fixed-fixture BF16/reference, confidence calibration, and later EXL3
     draft-fidelity probe
5. `GLM/quantize_glm5_2_dspark_8bit_mul1_markov_bf16.sh`
   - one pinned, restart-safe conversion launcher

### Existing files with surgical edits

1. `exllamav3/architecture/architectures.py`
   - register raw architecture `DSparkDraftModel`
2. `exllamav3/generator/generator.py`
   - recognize a DSpark cap while retaining the existing DFlash block-generator
     and GLM target-verifier path;
   - avoid adding a second speculative loop;
   - accept an explicit proposal length and pass only that contiguous prefix to
     the verifier;
   - implement fixed/shadow/dynamic modes and load a frozen calibration policy;
   - expose DSpark profiling counters separately from MTP labels where needed.
3. `GLM/bench_step3_decode_vs_ctx.py`
   - accept a DSpark model path/device;
   - make DSpark mutually exclusive with MTP and old DFlash;
   - report the same prefill, decode, acceptance, timing, and quality fields;
   - in shadow/dynamic modes, also report per-position confidence, cumulative
     calibration, selected-depth histogram, and verifier cost by window size.
4. `tests/test_glm_dflash_verify.py`
   - parameterize the existing cache/rewind contract at block size 8 where
     useful instead of duplicating verifier tests.

### Config behavior

`DSparkConfig` must read model dimensions from
`transformer_layer_config`, while reading these fields from the top level:

- `aux_hidden_state_layer_ids`
- `block_size`
- `draft_vocab_size`
- `mask_token_id`
- `markov_rank`
- `markov_head_type`
- `enable_confidence_head`
- `confidence_head_with_markov`

Reject unsupported variants explicitly in the first implementation:

- `markov_head_type != "vanilla"`
- `enable_confidence_head != true`
- `confidence_head_with_markov != true`
- reduced draft vocabulary or non-identity token remapping
- block size other than 8 for this checkpoint
- a target/draft vocabulary mismatch
- layer types other than the checkpoint's five `full_attention` layers

Set caps equivalent to DFlash for target attachment, cache behavior, and
uncalibrated conversion, plus a DSpark marker. The default proposal count is
`block_size - 1 == 7`.

## 6. Embedding and lm-head decision

The first BF16 reference implementation should load the checkpoint-owned
`embed_tokens` and `lm_head`, matching current vLLM behavior for this artifact.
This also avoids requiring full target-vocabulary logits from ExLlamaV3's
tensor-parallel lm head before adding the Markov bias.

Before producing the first quantized artifact, run a fixed-tensor equivalence
check against the full target source and the attached production target:

1. compare the checkpoint embedding rows used by the fixture, including mask
   token 154856;
2. compare checkpoint-owned versus attached-target base-logit top-k and final
   seven Markov proposals from identical draft hidden states;
3. record memory and measured head time for the checkpoint-owned path.

Only omit/borrow a duplicate tensor if the check shows it does not materially
change proposal tokens/acceptance and it solves a measured memory or dispatch
problem. Do not make target sharing an untested default merely because SGLang's
plain DFlash path does it. In particular, adding Markov bias to a TP-sharded
target lm head needs a real distributed vocab-reduction design; it is not part
of the first gate.

The initial production candidate may therefore keep its own lm head. The
embedding can be shared later if exact row equality is proven. Record the final
included/excluded tensor inventory in the output artifact.

## 7. Implementation phases and gates

### Phase 0 — CPU artifact/config audit

Implement `DSparkConfig` and architecture registration without touching the
runtime.

Checks:

- raw downloaded config loads without `trust_remote_code`;
- all nested Qwen3 dimensions and RoPE values match the table above;
- tensor names/shapes match every instantiated module;
- proposed export layers are exactly `[7, 22, 38, 54, 69]`;
- parameter inventory clearly identifies retained and ignored weights.

**Gate:** config/load-shape tests pass, unknown/unsupported variants fail with
specific errors, and no DFlash config behavior changes.

### Phase 1 — Markov/confidence heads and reference fixture

Add a small DSpark head with:

- checkpoint lm head;
- Markov token lookup;
- Markov vocab projection;
- sequential greedy recurrence;
- BF16 confidence projection over
  `[proposal_hidden, actual_previous_token_markov_embedding]`;
- FP32 sigmoid and cumulative-prefix probabilities;
- an explicit `DSparkDraftResult` containing seven tokens, seven confidence
  values, and selected lengths.

Tests must break these assumptions:

- later positions really depend on the previous sampled token;
- later confidence values use that same sampled previous token, not a
  teacher-forced token or an independently computed lookup;
- row 0 is not emitted;
- mask row count is exactly seven;
- batch rows do not leak previous tokens into each other;
- the actual tensor orientation is not accidentally transposed;
- confidence input order is `[hidden, markov_embed]`, and the loaded weight/bias
  shapes are `[1, 6400]` and `[1]`;
- confidence sigmoid is finite and bounded in `[0, 1]`;
- all-high confidence selects seven while an early low-value suffix selects a
  shorter contiguous prefix;
- policy boundary decisions follow the measured marginal-cost rule;
- device/dtype conversion does not move token IDs to floating point;
- a second request does not reuse the first request's anchor, proposals,
  confidence, or selected length.

Generate one short fixed reference using the pinned official Speculators code;
cross-check the seven token recurrence against the pinned sibling vLLM port.
Store only reproducible inputs and compact outputs needed for testing: token
IDs, selected target-state/top-k summaries, seven draft IDs, per-position
base/biased top-k, raw confidence logits, and sigmoid values. Do not store large
hidden-state dumps in git.

**Gate:** ExL BF16 produces the same seven greedy draft IDs and confidence
values within BF16 tolerance as the pinned official Speculators fixture. For
large logits, use bounded deltas/top-k overlap rather than exact equality where
kernel order differs.

**Outcome (2026-07-13 13:20 +08): PASS.** `DSparkOutputHead` now loads the raw
checkpoint-owned BF16 lm head, both rank-256 Markov matrices, and the BF16
confidence projection while retaining the normal EXL3 `Linear` load path for a
later quantized lm head. The deterministic real-weight fixture at
`tests/fixtures/dspark_glm52_output_head_reference.json` produced proposal IDs
`[9850,38746,93870,20,98244,127011,80364]`. Official Speculators versus ExL
parity was exact: base logits, biased logits, confidence logits, and sigmoid
probabilities all had max absolute delta `0`; the pinned vLLM-style Markov
algebra was bit-exact. Focused tests passed 20/20. Phase 1 is complete; proceed
to Phase 2 without changing the fixture input or reference revisions.

### Phase 2 — reuse DFlash cache and verifier runtime

Connect `DSparkModel` to:

- `DFlashAttention` and the existing five-layer backbone construction;
- `update_kv_from_target()`;
- `export_state_layers` using the validated DSpark map;
- `iterate_draftmodel_dflash_gen()` or a renamed generic parallel-block helper;
- `_glm_speculative_verify_active()`;
- existing target verify, acceptance, rewind, and draft-cache update logic for
  selected `S=K+1` windows from 2 through 8.

Prefer renaming a helper only if necessary for correctness/readability; avoid a
broad speculative-generator refactor.

Extend the current verifier tests for:

- full seven-token acceptance;
- rejection at positions 1, 4, and 7;
- zero accepted proposals;
- page-boundary positions/cache locations;
- five exported target snapshots in the correct order;
- target and draft logical cache lengths after partial acceptance;
- suffix cropping at `K=1`, an intermediate `K`, and `K=7`;
- shadow mode producing exactly the fixed-depth token/verifier stream;
- dynamic mode producing exactly the target-baseline emitted token stream;
- fresh second request in the same process.

**Gate:** focused CPU tests pass, the old DFlash tests pass unchanged, and GLM
MTP draft-only/generic tests remain unchanged and pass.

**Outcome (2026-07-13 13:31 +08): PASS.** `DSparkModel` now subclasses the
existing `DFlashModel`, reuses its five-layer non-causal backbone, target-state
projection, paged draft cache, GLM multi-row target verifier, rewind, and
accepted-prefix publication, while replacing only the input embedding and
output head with checkpoint-owned DSpark modules. The generator still has one
DFlash/block-draft loop: fixed and shadow modes verify all seven proposals;
single-request dynamic mode crops only the contiguous suffix to K in `{1..7}`;
multi-request dynamic mode deliberately falls back to all seven until grouped
per-request depths exist. Dynamic control requires a frozen policy artifact
carrying source, target, code, and calibration provenance. The focused CPU gate
passed **96/96**, including S=8 full acceptance, first/middle/tail rejection,
K=1/4/7 target-authoritative suffix windows, shifted state exports, second-
request isolation, old DFlash rewind tests, and unchanged GLM MTP/verifier
coverage. This is a CPU/static integration result only; proceed to Phase 3
without claiming a checkpoint load, generation, acceptance, or speed result.

### Phase 3 — BF16 GPU smoke and tap validation

Run all model-serving/load work in `tmux` with persistent logs.

Use a short prompt/minimodel-sized context to check:

- finite target exports at all five mapped layers;
- finite projected target state and draft K/V;
- non-causal eight-row draft forward;
- seven finite base+bias logits and seven proposal IDs;
- seven finite BF16-head/FP32-sigmoid confidence values from the correct
  sampled-token recurrence;
- target verify output remains coherent;
- draft cache rewinds to the accepted prefix;
- two sequential requests work in one process.

Compare both candidate export maps `[7,22,38,54,69]` and the deliberately wrong
unshifted control only in this correctness probe. The shifted map must match the
vLLM reference better; do not turn this into a performance sweep.

Use confidence in shadow mode for this smoke: it must be observable and logged,
but it must not alter fixed-depth verification yet.

**Gate:** the expected map wins the reference comparison, generation is finite
and non-degenerate, confidence matches the reference within tolerance, and no
cache/request-lifetime failure appears.

**Outcome (2026-07-13 13:50-13:59 +08): PASS.** The raw 3.81B-parameter BF16
checkpoint loaded beside the production 3.0bpw MUL1 target without changing
the exact eight-GPU target placement. All ten union taps needed for the shifted
and deliberately wrong maps were finite with shape `[1,255,6144]`; projected
states, the eight-row query state, draft K/V, and both rewind boundaries were
finite and nonzero. The shifted `[7,22,38,54,69]` projection matched an
independently expressed vLLM `fc -> RMSNorm` reference with max/mean absolute
delta `0.001953125 / 2.28e-8`, versus `1.800293 / 0.226306` for the unshifted
control. Loaded-head parity with official Speculators remained exact for all
base logits, Markov-biased logits, proposal IDs, confidence logits, and sigmoid
values; the vLLM Markov algebra was also exact.

Two real generator requests in one process were coherent, finite, and
cache-continuous, with all five taps observed and partial acceptance exercised.
They produced 16 tokens each with `unique/max_run` `15/1` and `14/1`; their
measured accepted tokens per verifier window were `1.600` and `2.286`. This is
a short correctness gate, not a throughput or local-acceptance calibration.
The first two logged attempts exposed and fixed probe-only gates: a squeezed
batch-1 confidence dimension, then an invalid shifted-map comparison based on
the target's accepted prefill MoE nondeterminism. The final map authority is
the direct projection reference. Proceed to Phase 4 only; do not infer a 32k
speed or promotion result from this smoke.

### Phase 4 — one 8-bit MUL1 conversion

Quantize one candidate only after BF16 correctness passes.

Initial policy:

- 8-bit MUL1 for the heavy linears: `fc`, the five-layer backbone, and
  checkpoint `lm_head`;
- uncalibrated/RTN conversion, as with DFlash;
- keep `embed_tokens`, both Markov matrices, all norms, and the confidence head
  in BF16;
- execute the BF16 confidence head in shadow mode during quantized validation;
- preserve source revision, SHA-256, tensor inclusion policy, and code commit in
  output metadata.

The launcher must refuse non-empty work/output directories and pin the source
hash. Run conversion in a named `tmux` session with a log under
`/home/remichu/logs`.

Validation:

- compile/load tensor completeness;
- actual per-device loaded bytes;
- no missing Markov/head tensors;
- BF16 versus 8-bit EXL3 seven-token top-1 agreement and top-k overlap from identical
  target states;
- BF16-source versus 8-bit-backbone confidence deltas, calibration drift, and
  selected-depth agreement from identical target states;
- acceptance against the same short target fixture.

**Gate:** finite load/forward, no catastrophic proposal or acceptance loss, and
the draft plus its 32k FP16 cache fit without changing the pinned target
placement. Do not create a 3bpw candidate.

**Outcome (2026-07-13 14:50 +08): PASS.** The single candidate is
`/mnt/nvme2n1/gallama2/models/GLM-5.2-DSpark-exl3-8bit-mul1-markov-bf16`:
4.6 GiB, 175 tensors, and exactly 37 MUL1 linears. The checkpoint-owned
embedding, both Markov matrices, confidence head, and norms remain BF16. Against
identical captured target states, quant and raw matched all seven proposal IDs
and every base/biased top-1; top-32 overlap was at least 0.96875, max logit
delta at most 0.22266 across repeated gates, confidence max delta at most
0.00153, and diagnostic selected-depth agreement 4/4. The quantized weights
plus 33,024-token FP16 draft cache fit beside the exact eight-GPU target
placement with 11.83 GiB free on cuda:0. Two sequential requests were coherent,
finite at every semantic input/output/cache boundary, cache-continuous, and
exercised partial acceptance. A probe initially inspected one ephemeral tap
after consumption and observed reused/corrupt storage; sampling it before the
real update proved the consumed input, projection, cache, and all subsequent
work finite. No model/runtime change was needed. Freeze this artifact and
proceed to Phase 5; do not build another quant candidate. That next step is now
complete with the NO-GO outcome below.

### Phase 5 — 32k fixed-depth shadow calibration

Use the production 3.0bpw MUL1 target, exact placement, natural text, and the
existing sparse/high-context stack. Run fixed depth seven with confidence in
shadow mode and the quality-safe eager S=8 target verifier. Keep experimental
verifier graphs off.

Run baseline and DSpark in the same loaded process. Report:

- target/draft paths, hashes, commit, exact command, GPU map, placement, reserve,
  and allocator setting;
- prompt tokens, chunk, cache size, warm/measured tokens, and sparse knobs;
- prefill tok/s and TTFT for both arms;
- decode tok/s for both arms;
- draft backbone, lm-head/Markov/confidence, verifier, and accept/bookkeeping
  time per window;
- per-position predicted confidence, actual conditional acceptance, reliability
  bins, mean absolute error, Brier score, and cumulative-product bias;
- per-position acceptance 1–7, emitted tokens/window `T`, and the selected-depth
  histogram that dynamic mode would have produced;
- loaded draft weights and draft K/V memory;
- generated text, unique-token/run symptoms, and coherence.

Also perform one bounded verifier-cost calibration inside this same process for
`S=2..8`, excluding JIT/warmup. This is policy calibration, not a configuration
benchmark sweep. Persist `V(S)`, `C_base`, confidence metrics, hashes, and the
safety margin in a small versioned JSON artifact. If raw sigmoid confidence is
systematically biased against the EXL3 target's observed acceptance, the
artifact may contain a position-wise monotonic calibration map; do not alter or
retrain checkpoint weights.

Use a disjoint held-out section of natural text to replay candidate depth
policies offline. The model-card `T=3.967` was measured against GLM-5.2 FP8 and
is only a hypothesis; neither it nor the upstream confidence scale is a local
promotion gate.

**Gate:** generation is coherent, cache/reuse is correct, confidence has useful
held-out ranking/calibration, and held-out cost replay predicts at least one
dynamic policy can beat the healthy baseline. A low fixed-depth `T` alone is
not a stop condition because cropping may make a shorter verifier window
profitable. Stop only if no `K`/confidence policy can win under measured costs.

**Outcome (2026-07-13 14:54-15:27 +08): NO-GO.** The decisive post-export-
snapshot-fix 32k same-process run measured target-only `368.2 prefill tok/s`,
`88,989 ms` TTFT, and `20.72 decode tok/s`, versus DSpark `370.5`, `88,445 ms`,
and `7.90` (`-61.9%`). Both generations were coherent. Across 59 verifier
windows DSpark accepted/rejected `1/405`; unconditional p1..p7 was
`0.017/0/0/0/0/0/0`, T was `1.017`, and the derived fixed-S8 window was
`128.7 ms`. The target-export clone fixed a real tensor-lifetime defect but an
exact rerun proved it was not causal for acceptance.

The single bounded 8k natural-text control also collapsed: target-only
`380.9 prefill / 23.88 decode tok/s` versus DSpark `399.9 / 8.26` (`-65.4%`),
p1 `0.034`, p2..p7 zero, T `1.034`, with both arms coherent. This rules out
32k context alone. The final independent raw-BF16 audit then compared the
entire ExL target projection, five draft layers, final norm, proposals, and
confidence with pinned native Speculators rather than vLLM. It matched all
seven proposal IDs exactly at 256 and 8,192 tokens; final-state cosine was
`0.999978/0.999944`, and confidence max delta was `0.00151/0.00222`.

No policy can rescue the observed production distribution. At 32k, K=1 has
only `T * C_base = 1.017 * 48.26 = 49.08 ms` total break-even budget, while the
unchanged quality-safe eager S=2 verifier alone costs 83.4 ms before the full
seven-row draft. K>1 does not increase observed T because p2..p7 are zero and
verifier cost is nondecreasing. Therefore the remaining `V(S)`/confidence
artifact would be decision-irrelevant and was intentionally not created.

The likely blocker is the checkpoint's `zai-org/GLM-5.2-FP8` training hidden-
state distribution versus the production 3.0bpw EXL3 target. Do not sweep
depth, confidence thresholds, or quant formats for this checkpoint.

### Phase 6 — 32k confidence-driven dynamic A/B (SKIPPED)

Phase 5 proved that even oracle K=1 cannot beat the baseline, so no frozen
policy artifact exists and this conditional phase is closed without a run.

Freeze the Phase-5 policy, switch to dynamic mode, and run exactly one
same-process 32k baseline/DSpark A/B on held-out natural text. The draft still
computes seven proposal/confidence pairs; the runtime verifies only the selected
contiguous prefix.

Report all Phase-5 throughput, timing, acceptance, memory, and quality fields,
plus:

- selected-depth histogram and mean `K`;
- confidence-policy time per window;
- predicted versus actual accepted-prefix length by selected depth;
- verifier milliseconds saved versus fixed S=8;
- any acceptance/emitted-token loss caused by cropping.

The emitted token stream must remain target-verified and coherent. Compare
against both the same-session non-speculative baseline and Phase-5 fixed-depth
shadow result. Stop if dynamic selection loses to the best healthy arm or if
the head has no useful cost/acceptance separation. A promotion candidate
requires at least +10% decode over the non-speculative baseline, not merely
break-even, while reporting both prefill and decode.

### Phase 7 — repeat, then prefill pipeline

Only if Phase 6 passes:

1. repeat the identical 32k dynamic A/B three times and use medians;
2. include a representative code/chat prompt without changing the candidate or
   calibration policy;
3. prove second-request reuse and fixed-depth rollback;
4. then design bounded-in-flight target-state exports for the F7 prefill
   pipeline.

The pipeline must not retain five full-prompt snapshots. Project/update each
chunk in order, preserve the promoted segment-completion lifetime rules, and
report both prefill and decode. A 64k run is allowed only after pipeline TTFT,
dynamic-confidence telemetry, and quality pass.

## 8. Performance reality and stop rules

The prior measured production S=8 target verifier costs about 165.3 ms at 32k.
At the checkpoint's reported `T=3.967`, a 21.56 tok/s baseline gives about
184.0 ms total break-even budget, leaving only 18.7 ms for draft plus
bookkeeping. A current 20.57 tok/s baseline leaves about 27.6 ms. This is a
tight budget for five Qwen3 layers plus full-vocabulary lm-head and seven
Markov projections.

Therefore stop rather than broadening the experiment when any of these occurs:

- BF16 cannot match the pinned vLLM seven-token reference;
- the validated tap map does not outperform the unshifted control;
- the draft/cache cannot fit the pinned production placement;
- 8-bit EXL3 materially destroys BF16 proposals/acceptance;
- confidence has no held-out relationship to acceptance or every measured
  depth policy loses under the verifier cost curve;
- quality-safe dynamic decode does not beat baseline;
- prefill remains materially below production after a decode win and a bounded
  pipeline attempt.

Do not compensate with stale target selections, relaxed verification, padded
prompts, deeper blocks, or a second quant format.

## 9. Logging and commit discipline

- Every load, conversion, correctness probe, or benchmark runs in `tmux` with a
  persistent log.
- Every such run gets a complete entry in `GLM/experiment_result.md`.
- Every performance entry includes prefill tok/s, TTFT, decode tok/s, settings,
  acceptance, and generation quality.
- Reference performance uses exact placement YAML.
- Commit each completed code/test/docs unit after validation.
- Keep all DSpark work and results under `GLM/`; do not update the root MiniMax
  experiment log.

## 10. Immediate implementation order

1. Add CPU-only `DSparkConfig` plus architecture registration.
2. Add the Markov sampler, BF16 confidence head, explicit draft result, and
   pinned official Speculators fixture test.
3. Build `DSparkModel` by reusing DFlash backbone/cache modules.
4. Parameterize the existing GLM DFlash verifier tests for dynamic S=2..8,
   shadow invariance, and suffix-only cropping.
5. Run one logged BF16 short-context smoke/tap-map validation in shadow mode.
6. Quantize one logged 8-bit MUL1 artifact with
   Markov/confidence/embeddings/norms in BF16.
7. Completed: the logged same-process 32k fixed-depth shadow calibration failed
   its cost/acceptance gate; no policy was frozen.
8. Skipped by gate: no confidence-driven dynamic A/B.
9. Closed NO-GO under the predeclared correctness, quality, and speed rules.
