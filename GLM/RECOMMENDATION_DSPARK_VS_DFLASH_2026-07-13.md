# Recommendation — GLM-5.2 DSpark versus DFlash

**Date:** 2026-07-13
**Scope:** static artifact/runtime audit only; GPUs were busy, so no model load,
quantization, acceptance probe, or performance benchmark was run.

**Final update (2026-07-13 15:27 +08): the bounded implementation/gate below
was completed and is NO-GO for the production target.** The exact 32k result
was target-only `368.2 prefill / 20.72 decode tok/s` versus DSpark `370.5 /
7.90` (-61.9%), p1 `0.017`, p2..p7 zero, T `1.017`, coherent. An 8k control
also lost 65.4% with T `1.034`. Raw ExL matched pinned native Speculators BF16
for all seven proposals at both 256 and 8192 tokens, so the result is not a
vLLM/ExL port-semantics failure. The likely cause is the FP8-training-verifier
versus production-3.0bpw hidden-state distribution mismatch. Preserve the
original pre-gate analysis below for provenance, but supersede its conditional
recommendation: do not run dynamic confidence, another depth, or another quant
format for this checkpoint.

## Outcome

The RedHatAI DSpark checkpoint is a credible **acceptance-improving successor**
to the old UCloud DFlash checkpoint, but it is **not an immediate speed win on
the current ExLlamaV3 production stack**.

DSpark is worth one bounded 32k sparse acceptance/performance gate after the
GPUs are available and after a small ExLlamaV3 port. It is not worth claiming a
production benefit from the model-card acceptance alone, and it should not be
promoted or tested at 64k before passing 32k.

The main reason is target-verifier economics. The checkpoint reports mean
emitted length `T=3.967`, but the already measured production S=8 verifier costs
`165.3 ms` at 32k. Against the same-session DFlash baseline (`21.56 tok/s`,
`46.38 ms/token`), `T=3.967` provides a total break-even budget of only
`184.0 ms`, leaving **18.7 ms** for the complete DSpark draft and bookkeeping.
Using the current documented native 32k baseline (`20.57 tok/s`) leaves
**27.6 ms**. A 10% decode win leaves only **2.0-10.0 ms**, which is not credible
for a five-layer 1.904B-parameter drafter without a materially faster verifier.

This is still much better than the old DFlash checkpoint's measured `T=1.778`:
DSpark can plausibly approach break-even, while old DFlash was mathematically
unable to win. If S=8 target verify can later fall from `165 ms` toward the
previously proposed `~120 ms` range without losing quality, the reported DSpark
acceptance would leave enough room for a real win.

## Downloaded artifact

- Hugging Face model: `RedHatAI/GLM-5.2-speculator.dspark`
- Pinned revision: `a278cc09c65def2b23cabb6d2273d911a811135e`
- Local path:
  `/mnt/nvme2n1/gallama2/models/GLM-5.2-speculator.dspark`
- Download tmux/log: `glm52-dspark-download`,
  `/home/remichu/logs/glm52-dspark-download-20260713.log`
- `model.safetensors`: `7,614,140,882` bytes
- SHA-256:
  `f37949296ef25ea6549dbb81d3d3f4f5084a70358d26bd16a10ef42fa328311c`
- Safetensors metadata opened successfully on CPU: 64 tensors,
  3,807,067,009 parameters.

The checkpoint includes duplicate standalone target weights:

| component | parameters |
|---|---:|
| target `embed_tokens.weight` | 951,582,720 |
| target `lm_head.weight` | 951,582,720 |
| independently loaded DSpark component | **1,903,901,569** |
| total checkpoint | 3,807,067,009 |

The independent component is about `3.55 GiB` in BF16. The Markov head contains
79,298,560 parameters, so DSpark is only about 4.3% larger than the audited old
DFlash independent component (1,824,596,608 parameters). The confidence head
is only 6,401 parameters.

## Implementation comparison

| property | old UCloud DFlash | RedHatAI DSpark | consequence |
|---|---|---|---|
| backbone | five full-attention Qwen3 draft layers | same | existing DFlash backbone is reusable |
| block | 16 rows / 15 proposals | 8 rows / 7 proposals | cheaper draft and S=8 verify, less low-value tail |
| target taps | `[1,20,38,56,75]` | aux IDs `[8,23,39,55,70]` | new export map must be validated, not copied from old DFlash |
| parallel logits | each mask position sampled independently | same base logits | DSpark retains one parallel backbone pass |
| intra-block dependency | none | rank-256 Markov bias from the previously sampled token | later draft tokens are better conditioned; seven lightweight sequential output-head steps |
| confidence | none | per-position acceptance predictor | could crop low-confidence tails, but is not wired into current vLLM inference and has no ExLlamaV3 path |
| model-card mean emitted length | workload-dependent claims did not transfer locally | `T=3.967` on held-out exact-FP8 validation | promising, but optimistic for the EXL3 3.0bpw target |
| loaded draft weights | 1.825B independent params | 1.904B independent params | small weight increase; draft KV remains the larger long-context issue |

DSpark runs the five-layer DFlash-style non-causal backbone once. It then walks
the seven draft positions left-to-right. At each position it embeds the
previous sampled token through `markov_w1` (`V x 256`), projects it through
`markov_w2` (`256 x V`), adds that bias to the corresponding base logits, and
samples the next token. The confidence head consumes backbone hidden state plus
the Markov embedding, but the current vLLM loader explicitly skips confidence
weights for inference.

## Current ExLlamaV3 gaps

The downloaded checkpoint is not loadable as-is. A CPU config probe at repo
state `eabbdf6` fails with:

```text
AssertionError: Unknown architecture DSparkDraftModel
```

The existing ExLlamaV3 `DFlashConfig` expects the older flat DFlash config and
nested `dflash_config` keys. DSpark uses Speculators format with a nested
`transformer_layer_config`, top-level `aux_hidden_state_layer_ids`, and two new
Markov tensors. The minimal port would need:

1. Parse/register `DSparkDraftModel` and the Speculators nested transformer
   config while reusing the DFlash backbone.
2. Validate the DSpark tap convention against target post-block exports. vLLM
   maps Speculators aux IDs through its own `i-1` convention; this must not be
   guessed from the old checkpoint.
3. Add the rank-256 Markov embedding/projection and sequential greedy sampling
   after the one-pass backbone logits.
4. Keep the existing GLM DFlash target-verifier/cache-rewind contract for the
   seven proposed tokens.
5. Ignore the confidence head for the first correctness gate, matching current
   vLLM inference; consider dynamic cropping only after fixed-depth acceptance
   is measured.

No new target-verifier design is required. The existing DFlash target-verify
route and tests are the right base.

## Production risks that DSpark does not solve

- **Target mismatch:** training/validation used `zai-org/GLM-5.2-FP8`; local
  production uses EXL3 3.0bpw MUL1. The old DFlash model-card acceptance did not
  transfer to this target (`T=1.778` locally), so `T=3.967` is an upper-bound
  hypothesis, not a local result.
- **Long-context TTFT:** the current DFlash path cannot use the F7 wavefront
  prompt pipeline. The prior 32k run fell from `1474.7` to `347.7` prefill
  tok/s. DSpark needs the same five target snapshots and draft-cache population,
  so it inherits this blocker.
- **Draft KV memory:** five layers x 64 KV heads x head-dim 64 with FP16 K/V is
  about `5 GiB` at 64k, unchanged from DFlash. A bounded draft window is still
  needed before a 64k production gate.
- **Verifier floor:** reported acceptance is not high enough for a comfortable
  win with the current `165.3 ms` S=8 eager verifier. Runtime/graph work becomes
  useful only after local acceptance passes and/or the verifier is materially
  cheaper.

## Recommended gate after GPU permission

Do not run a sweep. Use one candidate and one production-shaped gate:

1. Implement the minimal CPU-testable DSpark loader and sequential Markov
   sampler; retain fixed depth 7 and ignore confidence initially.
2. Quantize one independent-component candidate only: EXL3 4.0bpw MUL1, without
   duplicate target embedding/lm-head.
3. Run one same-process 32k sparse A/B on the production 3.0bpw target, with
   exact placement, prefill + decode throughput, `T`, per-position acceptance,
   verifier/draft/bookkeeping timing, and coherent generation.
4. Continue only if `T >= 3.5` and decode beats baseline. Promotion work should
   require at least +10%, which likely also requires a cheaper S=8 verifier.
5. Do not attempt 64k, DFlash pipeline integration, confidence-based dynamic
   cropping, or verifier graphs until the 32k decode gate wins.

## Bottom line

**Final answer: not with this checkpoint/production-target pairing.** The
bounded local gate was run and acceptance fell to T `1.017`, making even an
oracle K=1 slower than baseline before draft cost. The reusable DSpark runtime
can be reconsidered only for a checkpoint trained against the production
target or a materially closer representation; this artifact does not justify
broader optimization.

Primary references:

- <https://huggingface.co/RedHatAI/GLM-5.2-speculator.dspark>
- <https://github.com/vllm-project/speculators/tree/6030a44f2f25c53c031d82caa46631311c1a920a/src/speculators/models/dspark>
- <https://github.com/vllm-project/vllm/commit/2b753ad200d52a2dc16e61ff3c92a45711e2750c>
- `GLM/RECOMMENDATION_DFLASH_SPEED_2026-07-11.md`
