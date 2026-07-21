# Result: two-PRO SM120 P2P EP island runtime — NO-GO

**Date:** 2026-07-14 01:39 +08

**Decision:** Stop this track. The opt-in same-process EP runtime was
implemented and its direct-P2P component passed, but it cannot match optimized
layer split for single-token decode and it misses the S4 development gate in
two clean canonical 32k runs. Because non-MTP parity is a prerequisite of the
requested combined goal, the full-model and MTP phases were not funded.

## What was implemented

- explicit `ep` segmented topology and exact medium26 placement;
- owner `[0,128)` / peer `[128,256)` whole-expert loading without a TP process
  group;
- one shared persistent hidden+route wire and one return buffer;
- same-process cross-device CUDA stream/event ordering and direct P2P copies;
- EP-only allocation-free grouped expert execution for S<=16;
- owner-only router, attention/cache/indexer, shared expert, residual, norm,
  and output path;
- an explicit `GLM_MOE_EP_ISLAND=1` rollback gate; defaults are unchanged.

## Decisive results

All runs used the production 3.0bpw MUL1 medium26 fixture, physical GPUs `0,6`
(two RTX PRO 6000 Blackwell cards), exact placement, a 32,768-token WikiText
prompt, FP16 cache 33,536, chunk 2,048, sparse gather at 32k, 8 warm + 64
measured S1/S4 windows, and 24-token greedy generation.

| arm | prefill tok/s | TTFT | S1 | decode tok/s | S4 | quality |
|---|---:|---:|---:|---:|---:|---|
| grouped LS control | 2022.23 | 16.204s | **15.219ms** | **65.71** | **24.063ms** | finite, coherent |
| EP gate 1 | **2035.78** | **16.096s** | 17.377ms | 57.55 | 25.993ms | S1 parity pass; S4 parity fail; coherent |
| EP final | 2015.70 | 16.256s | 17.994ms | 55.57 | 25.631ms | S1 parity pass; S4 parity fail; coherent |

The final arm passed the 95%-of-LS prefill requirement but lost S1 by 18.2%
latency and S4 by 6.5%, while also missing the absolute `<=23.2ms` S4 gate by
10.5%. Its frozen S4 comparison had cosine min `0.8281`, top-32 overlap min
`0.09375`, and 0/4 argmax matches. FP32 return improved cosine over the first
BF16-return arm but did not repair the contract.

## Why the component win did not survive

The exact current wire itself was not the problem. At S4 it measured
`217.825us` versus `420.661us` all-local; at S1 it was `101.591us` versus
`99.028us`. In the full module, however, routing/shared-expert sequencing,
two-device launch/rendezvous overhead, and the integrated expert-bank path
consumed most of the projected saving. The final instrumented S4
BlockSparseMLP total was `9.548ms` versus `11.089ms` LS—only `1.541ms` saved
across 23 MoE layers—while end-to-end S4 still regressed by `1.568ms`.

S1 also cannot fall back to the all-local path without keeping all 256 experts
on the owner, which violates the plan's explicit stop condition and defeats the
full-model memory/placement premise.

## Artifacts

- LS control: `/home/remichu/logs/glm-ep-island/ls-32k.{log,json}`
- first EP gate: `/home/remichu/logs/glm-ep-island/ep-32k.{log,json}`
- final EP gate: `/home/remichu/logs/glm-ep-island/ep-32k-r2.{log,json}`
- exact-wire component:
  `/home/remichu/logs/glm-ep-island/runtime-wire-component.{log,json}`
- frozen LS logits: `/home/remichu/logs/glm-ep-island/ls-32k-reference.pt`

## Reopen condition

Reopen only with a materially different execution model that removes the
per-layer owner/peer rendezvous or makes the peer contribution available
without putting the shared/router/residual path on the critical path. Do not
continue packing, stream, expert-balance, full-model placement, or MTP tuning
on this implementation.
