# GLM-5.2 MUL1 quant quality comparison — 2026-07-14

## Result

All three full-model MUL1 quants and a 3.0bpw + HQ8 composite were compared
against the same BF16 reference on 100 non-overlapping WikiText-2 rows of 2048
tokens. The BF16 perplexity was identical in every arm (`2.87269810`),
confirming that the token set and reference path were held constant.

| Measurement | 2.0bpw MUL1 | 3.0bpw MUL1 | 3.1bpw HQ8 MUL1 | 4.09bpw HQ8 MUL1 | BF16 reference |
|---|---:|---:|---:|---:|---:|
| Effective body BPW | 2.00 | 3.00 | **3.124** | 4.09 | 16.00 |
| LM-head BPW | 8 | 8 | 8 | 8 | 16 |
| Indexer BPW | 6 | 6 | 6 | 6 | 16 |
| Model size | 181.241 GiB | 269.708 GiB | **277.080 GiB materialized** | 361.455 GiB | 1.4 TiB directory |
| Perplexity ↓ | 4.87896367 | 3.09439348 | **3.02548118** | 2.90973729 | 2.87269810 |
| Label top-1 ↑ | 62.53% | 72.55% | **73.18%** | 74.18% | 74.55% |
| Top-1 agreement vs BF16 ↑ | 72.29% | 88.19% | **90.19%** | 93.81% | 100% |
| KLD quant → BF16 ↓ | 0.66674411 | 0.14699423 | **0.10748635** | 0.04197311 | 0 |
| KLD BF16 → quant ↓ | 1.21039961 | 0.17958203 | **0.12126030** | 0.04281979 | 0 |

The comparison covers 204,700 next-token positions per model (`100 × 2047`).
“Label top-1” is next-token accuracy on WikiText-2. “Top-1 agreement” is exact
argmax agreement between the quant and BF16 distributions at the same position.

## Interpretation

- Uniform 2.0bpw is too aggressive: it loses 15.90 percentage points of BF16
  top-1 agreement versus 3.0bpw and has strongly asymmetric KLD
  (`0.667/1.210`), consistent with a materially distorted distribution.
- 3.0bpw is the practical uniform baseline: 88.19% top-1 agreement and
  `0.147/0.180` KLD at 269.708 GiB.
- The **3.1bpw HQ8 MUL1** candidate replaces the 3.0bpw target attention,
  shared-expert, and three dense MLP
  groups with the 4.09bpw source's forced 8-bit tensors is a strong
  quality-per-size win. It costs 7.372 GiB of packed tensors (+2.7%), raises
  top-1 agreement by 2.00 points, and reduces KLD by 26.9%/32.5%. Its effective
  body bitrate is 3.124bpw and its materialized repository is 277.080 GiB.
- 4.09bpw is close to BF16: label top-1 is only 0.37 percentage points below
  BF16, top-1 agreement reaches 93.81%, and KLD falls to about `0.042` in both
  directions. It costs another 91.747 GiB over 3.0bpw, however.
- The next capacity/speed quant should therefore be mixed-bit. Use low bits only
  for weights proven insensitive and spend 3–4 bits on modules/layers that
  recover most of the 4.09bpw quality. Do not use the uniform 2.0bpw quant as
  the production target solely for its size.

## Method

Evaluator: `eval/model_diff.py`, parent code state `6ce8668`, project Python
environment `exl_glm`.

- Dataset: WikiText-2 raw test split
- Rows/sequence: 100 rows × 2048 tokens, batch size 1
- Reference: `/home/remichu/gallama/models/GLM-5.2-Full`
- Runtime: `GLM_MLA_MODE=latent`, `GLM_MLA_ABSORBED=0`,
  `EXL3_INT8_GEMV=0`
- Allocation: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- 2.0 and 3.0 ran sequentially on RTX PRO 6000 UUID
  `GPU-afdb5899-f06d-d000-def4-df682d08a893`.
- At the user's request, 4.0 ran concurrently on the second RTX PRO 6000 UUID
  `GPU-24d0f2c8-1f83-0e4c-71c3-325d845891a5`; the jobs remained isolated by
  CUDA visibility and only shared storage reads.
- The 3.1bpw HQ8 arm used the 3.0bpw base plus
  `GLM/glm5_2_hybrid_3p0_hq8_attn_shared_dense.yaml` directly through
  `eval/model_diff.py --override`; it is bit-identical to the intended
  materialized composite without writing another full model copy.

Logs:

- `/home/remichu/logs/glm-mul1-quant-quality-20260714/modeldiff-2.0bpw.log`
- `/home/remichu/logs/glm-mul1-quant-quality-20260714/modeldiff-3.0bpw.log`
- `/home/remichu/logs/glm-mul1-quant-quality-20260714/modeldiff-4.0bpw-parallel.log`
- `/home/remichu/logs/glm-3p0-hq8-quality-20260714/modeldiff-3p0-hq8-overlay.log`

This was a teacher-forced distribution-quality evaluation, not a serving-speed
benchmark. It did not allocate a production KV cache or measure prefill/decode
throughput, and it did not perform greedy generation.

## Q8 serving capacity

The exact 3.1bpw composition subsequently passed a **704,512-slot Q8 cache
(688 Ki tokens)** on the eight-GPU selective-EP placement. The short capacity
gate measured 212.80 prefill tok/s, 4812.0 ms TTFT, and 17.18 decode tok/s with
coherent greedy generation (9 tokens, 8 unique, max run 1). This was a
capacity-mechanics profile with graphs and the prefill pipeline disabled, not a
production-speed benchmark.

The tightest GPU retained only 0.061 GiB physical free VRAM after warmup, so
688 Ki is the maximum validated capacity setting; 672 Ki is the safer fallback
for allocator or startup jitter. Artifacts are under
`/home/remichu/logs/glm-3p1-q8-capacity/`.
