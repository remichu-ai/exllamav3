# Result: island V3 P0 exposure attribution

**Date:** 2026-07-14 +08
**Decision:** PASS P0; proceed to P1 selective owner-full/peer-duplicate placement.

## Direct measurements

The production-MUL1 medium26 whole-expert island was profiled at the canonical
32k sparse S4 shape on physical GPUs 0 and 6, two RTX PRO 6000 Blackwell cards.
The non-synchronizing host profile retained normal performance shape
(`25.173ms` S4 over a short sample versus the retained clean `25.631ms`).

| observable | S4 window | per MoE layer | accounting note |
|---|---:|---:|---|
| island host/enqueue block | **4.146ms** | **180.2us** | direct `perf_counter`; causal host term |
| ├ peer enqueue | 1.632ms | 71.0us | Python peer forward dispatch |
| ├ owner enqueue | 1.464ms | 63.6us | owner grouped/shared dispatch |
| ├ pack + input event | 0.644ms | 28.0us | three pack launches + record |
| └ finish enqueue | 0.405ms | 17.6us | wait/copy/add enqueue |
| EP owner internal CUDA gaps | 15.729ms | 683.9us | Nsight-instrumented; inclusive manifestation |
| LS owner internal CUDA gaps | 8.321ms | 361.8us | identical Nsight control |
| **excess owner gaps, EP−LS** | **7.408ms** | **322.1us** | includes the host term; do not add to it |
| peer device busy | 4.010ms | 174.3us | 3.166ms overlaps owner |
| peer-only critical activity | **0.844ms** | **36.7us** | upper bound; included in excess gaps |
| both P2P directions | **0.069ms** | **3.0us** | 23 outbound + 23 return copies |

The plan's integrated-versus-component overhead estimate is approximately
`5.0ms/window`. The directly bracketed island host work is `4.146ms`, or about
**83%** of that budget. This alone clears P0's `host dispatch + exposed idle >=
60%` gate. Nsight independently shows the expected manifestation: the EP arm
has `7.408ms` more owner timeline gaps than LS even though owner device busy
drops by `3.119ms`; 79% of peer compute already overlaps owner work, and P2P
transport is negligible.

The host and idle rows are deliberately not summed. Host dispatch creates the
device gaps, so treating them as independent buckets would double-count the
same exposure. The conservative non-overlapping statement is sufficient for
the decision: `4.146ms` is directly host-resident; at most `0.844ms` is a
peer-only critical-path bound; the residual of the clean approximate `5ms`
budget is small and cannot overturn the gate.

## Artifacts

- Host run: `/home/remichu/logs/glm-island-v3/p0-host-r2-32k.{log,json}`
- EP timeline: `/home/remichu/logs/glm-island-v3/p0-timeline.{nsys-rep,sqlite}`
- EP analysis: `/home/remichu/logs/glm-island-v3/p0-timeline-analysis.json`
- LS timeline: `/home/remichu/logs/glm-island-v3/p0-ls-timeline.{nsys-rep,sqlite}`
- LS analysis: `/home/remichu/logs/glm-island-v3/p0-ls-timeline-analysis.json`

## Conclusion

P0 passes. The whole-expert island is device-efficient and host-dispatch
limited. P1 should restore the owner's full native expert bank, duplicate only
the peer half on the otherwise-idle second PRO, and bypass the island for
prefill/S1. P2 remains responsible for collapsing the measured `~180us/layer`
Python chain to the `<=15us/layer` target.
