# Result: island V3 P5 verifier-only gate

**Date:** 2026-07-14 +08
**Decision:** PASS P5; promote the selective island for medium26 verifier
windows only. Non-MTP S4 remains closed. Full-model use requires P6.

## Matched 32k result

Both arms used the production GLM-5.2 3.0bpw MUL1 medium26 weights, physical
GPUs `0,6` (two RTX PRO 6000 Blackwell cards), the identical WikiText input
hash `1aed9f00302cbaa791d76741a02b460bfa1b443c1812f323d20001e04586ac31`,
FP16 cache 34,048, prompt 32,768, chunk 2,048, 8 warm and 64 measured calls,
and 24 greedy quality tokens. Sparse prefill and sparse gather were active;
the V1 128-slot verifier workspace, grouped verifier MoE, fused S-row indexer,
MUL1 int8 GEMV, BSZ1 GEMV, and expandable allocator were enabled. Pipeline,
outer decode graphs, and the rejected P2 peer graph/C++ enqueue were off.

| metric | fresh LS control | selective island | delta |
|---|---:|---:|---:|
| prefill tok/s | 2034.31 | 2021.15 | -0.65% |
| TTFT | 16107.7 ms | 16212.6 ms | +0.65% |
| S1 | 14.506 ms | 14.870 ms | +2.51% |
| S1 decode tok/s | 68.94 | 67.25 | -2.45% |
| **S8 window** | **48.269 ms** | **26.760 ms** | **-44.56% / 1.80x** |
| instrumented BSM | 23.544 ms | 13.346 ms | -10.198 ms |
| instrumented attention | 26.953 ms | 25.471 ms | -1.482 ms |

The P5 gate required an S8 net win of at least 15%; the measured 44.6% win
clears it by a wide margin. The selective policy also behaved as designed:
prefill and S1 never entered island dispatch and stayed within the P1/P5 noise
budgets. Only rows 2 through 16 use owner routes `<128` plus the peer's
duplicate routes `>=128`.

## Quality

Both arms were finite and non-degenerate:

- LS: 24 tokens, 22 unique, max run 1.
- Island: 24 tokens, 24 unique, max run 1.

The generated streams differed, as expected under accepted GLM prefill and
shape-dependent drift, but both were coherent enough for this medium26
quality gate. No CUDA/OOB, stale-buffer, memory, or event-order symptom was
observed.

## Artifacts

- LS tmux/log/JSON: `glm-island-v3-p5-ls-32k`,
  `/home/remichu/logs/glm-island-v3/p5-ls-32k.{log,json}`
- Island tmux/log/JSON: `glm-island-v3-p5-ep-32k`,
  `/home/remichu/logs/glm-island-v3/p5-ep-32k.{log,json}`

## Boundary and next action

This is a verifier-only medium26 promotion, not a full-model or non-MTP
promotion. Keep prefill, ordinary S1 decode, and non-MTP product traffic on
the native LS owner path. P2 proved that further S4 host-dispatch tuning is
not funded. P6 must now find a memory-feasible full-model topology, account
for prefill-wavefront double booking, and beat a matched full-model LS control
at 16k and then 32k before any production integration.
