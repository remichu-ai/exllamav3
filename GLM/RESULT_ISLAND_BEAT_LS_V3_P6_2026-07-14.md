# Result: island V3 P6 full-model topology gate

**Date:** 2026-07-14 +08
**Decision:** NO-GO. Keep the P5 verifier-only promotion limited to medium26;
do not integrate the island into the full production model.

## 16k full-model result

The matched topology used the production GLM-5.2 3.0bpw MUL1 model and exact
`25/22/6/5/5/5/5/5` layer placement on physical GPUs `0,6,7,2,1,3,4,5`:
two RTX PRO 6000 Blackwell cards, one RTX 5090, one RTX 4090, and four RTX
3090s. Both completed runs used input hash
`0f1ffd18a37aca28aaaf5ecccc8e29ca45c4ee5a72ae8f886ab37a56e6b3d761`,
FP16 cache 16,896, prompt/chunk 16,384/2,048, 4 warm and 16 measured calls,
production wavefront prefill with graphs, the sparse stack, grouped verifier
MoE, MUL1 int8 GEMV, BSZ1 GEMV, and expandable allocator.

The candidate kept all native layers in place and duplicated only expert routes
`[128,256)` for owner layers `[21,25)` on the second PRO. Prefill and S1 bypassed
the island; only verifier widths 2 through 16 could use it.

| metric | initial all-LS control | four-layer island | raw delta |
|---|---:|---:|---:|
| prefill tok/s | 811.87 | 1205.71 | +48.51% |
| TTFT | 20180.5 ms | 13588.7 ms | -32.66% |
| S1 synchronized | 45.691 ms | 44.111 ms | -3.46% |
| S1 decode | 21.89 tok/s | 22.67 tok/s | +3.56% |
| **S8 synchronized** | **154.654 ms** | **151.597 ms** | **-1.98%** |
| quality | 24 tok, unique 23, max run 1 | 24 tok, unique 22, max run 1 | both coherent |

The prefill delta is not credited to the island: both arms execute the same
native local prefill path, and the candidate ran after the first control had
populated compilation caches. An immediate cache-warm LS rerun was attempted
to replace the control, but it segfaulted at graph-pipeline prefill start after
a clean 58.2-second load. It supplied no performance or quality result. The
directly attributable S8 saving is only 3.057 ms per full 78-layer window, or
1.98%, far below P5's 15% promotion bar.

## Memory gate

One routed layer measured 3.515 GiB, including 1.693 GiB per 128-expert half;
four peer halves therefore added 6.773 GiB. Despite matching the approximate
weight of fewer than two full layers, the candidate failed at native layer
20/22 with 8 GiB peer reserve. It loaded only when cuda:1 reserve was reduced
to 1 GiB. That leaves inadequate confidence for the required 32k cache gate.
Moving native layers from the PRO to the slower tail GPUs would also work
against P6's requirement to beat all-LS TTFT.

## Decision and cleanup

P6 required a credible 16k win before funding 32k. The small S8 gain and weak
memory margin fail that condition, so 32k was skipped. The experimental
selective-layer duplication parser/runtime, peer-reuse compiler allowance, and
candidate YAML were removed. The benchmark harness retains only its generally
useful `--prefill-pipeline` option so future full-model comparisons measure
production wavefront TTFT. Python compilation and the focused topology,
verifier, and Nsight regression suite passed after cleanup: **45 tests**.

Artifacts:

- Initial LS: `/home/remichu/logs/glm-island-v3/p6-ls-16k.{log,json}`
- 8 GiB-reserve load failure: `/home/remichu/logs/glm-island-v3/p6-ep4-16k.log`
- Loaded island: `/home/remichu/logs/glm-island-v3/p6-ep4-r1-16k.{log,json}`
- Cache-warm LS segfault: `/home/remichu/logs/glm-island-v3/p6-ls-r1-16k.log`

The overall V3 plan is complete: P5 remains a real medium26 verifier-only
result, while non-MTP S4 and full-model deployment are closed. Reopen the
full-model path only with materially more free peer memory or a verifier design
that saves substantially more than four duplicated layers can provide.
