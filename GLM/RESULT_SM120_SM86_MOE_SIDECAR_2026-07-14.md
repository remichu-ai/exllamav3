# SM120 attention owner + SM86 MoE sidecar feasibility result

Date: 2026-07-14 +08

## Decision

**NO-GO for production runtime integration.** Keeping MLA/DSA and the residual
path entirely on an RTX PRO 6000 while RTX 3090 cards execute only routed-MoE
expert shards is numerically sound, but the realistic static expert partition
does not meet the medium-26 S4 latency gate. No full-model implementation or
benchmark is funded by this result.

## Gate and test shape

The fair medium-26 single-SM120 reference is `24.437 ms` per S4 window. The
development gate is `23.2 ms`, so a sidecar must save at least `1.237 ms` over
the 23 MoE layers, or about `53.8 us` per MoE layer.

The probes load real layer-30 tensors from the production 3.0-bpw MUL1 model:

```text
/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1
```

They run the production grouped routed-GEMV kernels for gate, up, activation,
down, and weighted route reduction. The SM120 owner and SM86 sidecars use
separate CUDA streams. Inputs and routing metadata travel owner-to-sidecar once
per layer; each sidecar returns one BF16 accumulated hidden row per token.

Hardware:

```text
owner:    physical GPU 0, RTX PRO 6000 Blackwell, SM120
sidecars: physical GPUs 1/3/4/5, RTX 3090, SM86
```

`torch.cuda.can_device_access_peer()` is false for every tested SM120/SM86
pair. Cross-device copies work through the CUDA fallback, but there is no
usable CUDA peer-access path. The measured S4 round trip was about `90 us` for
one 3090, `186 us` for two, and `390 us` for four.

## Results

All values below are median wall time per routed-MoE layer. The medium-26
projection applies the measured per-layer delta to the fair `24.437 ms` S4 or
`14.769 ms` S1 reference across 23 MoE layers.

| topology | width | local baseline | sidecar E2E | delta/layer | projected window | result |
|---|---:|---:|---:|---:|---:|---|
| one 3090, fixed 6+2 | S1 | 94.039 us | 196.939 us | +102.900 us | 17.136 ms | no-go |
| one 3090, fixed 6+2 | S4 | 390.863 us | 410.223 us | +19.360 us | 24.882 ms | no-go |
| one 3090, fixed 7+1 | S4 | 388.815 us | 361.172 us | -27.643 us | 23.801 ms | no-go |
| four 3090s, fixed 4+1+1+1+1 | S4 | 390.593 us | 466.140 us | +75.547 us | 26.175 ms | no-go |
| two 3090s, ideal fixed 6+1+1, confirmed | S4 | 413.015 us | 353.478 us | -59.537 us | 23.068 ms | ideal-only pass |
| two 3090s, static expert-ID ranges | S4 | 411.134 us | 377.365 us | -33.769 us | **23.660 ms** | **no-go** |

The ideal two-sidecar arm forced exactly one route from every token to each
3090. The realistic follow-up instead assigned fixed expert ranges:

```text
SM120: [0, 48)
3090-0: [48, 56)
3090-1: [56, 64)
```

Across 500 rotating S4 route patterns, actual mean routes per token were
`6.0025 / 1.0025 / 0.9950`. Every worker received the full top-8 route table;
the grouped kernel skipped experts outside its owned range. This matches the
static whole-expert execution model without a host packing loop. It reduced the
routed body by `33.769 us/layer`, only 63% of the `53.8 us/layer` required.

## Correctness

Every completed arm was finite. For the decisive static partition, adding the
two BF16 sidecar partials to the owner result versus all eight experts on SM120
gave:

```text
cosine   0.99999976
relmean  0.00062710
max_abs  0.00143045
```

The architecture is therefore numerically viable; the rejection is purely a
performance and full-model placement decision.

## Why the ideal pass does not fund integration

The realistic static result projects to `23.660 ms`, missing the `23.2 ms`
gate by `0.460 ms`. It is already optimistic because it excludes persistent
worker command handling, full-model expert placement, and any additional
residual/route orchestration.

Full-model memory makes the topology less favorable. A 24-GiB 3090 can hold
only an expert fraction, not the complete MoE, while one 96-GiB RTX PRO 6000
cannot hold attention plus the remaining 75% of a 744B model's routed experts.
Using more 3090 shards is required for capacity, but the measured four-sidecar
fan-out is slower than local SM120 execution before runtime overhead.

S1 is also unsuitable for sidecar dispatch: even the single-3090 6+2 component
was more than twice the local routed-body latency. An S1 fallback to local
execution avoids that regression but does not repair S4 or full-model memory.

## Revisit conditions

Reopen only if at least one structural condition changes:

- direct low-latency peer transport or NVLink becomes available;
- a materially faster truly batched SM86 routed-expert kernel lowers the remote
  critical path;
- expert weights become small enough that one/two fast owners hold a much
  larger local fraction, avoiding multi-3090 fan-out; or
- the remote workers are SM120-class rather than SM86.

## Artifacts

Reusable probes:

- `GLM/probe_moe_sidecar_sm120_sm86.py`
- `GLM/probe_moe_sidecar_group_sm120_sm86.py`

Logs and JSON:

```text
/home/remichu/logs/glm-sm120-sm86-sidecar-staged-20260714.{log,json}
/home/remichu/logs/glm-sm120-sm86-sidecar-s4-7-1-20260714.{log,json}
/home/remichu/logs/glm-sm120-sm86-sidecar-group-s4-20260714.{log,json}
/home/remichu/logs/glm-sm120-sm86-sidecar-group2-s4-20260714.{log,json}
/home/remichu/logs/glm-sm120-sm86-sidecar-group2-s4-confirm-20260714.{log,json}
/home/remichu/logs/glm-sm120-sm86-static-group2-s4-20260714.{log,json}
```

The first `/home/remichu/logs/glm-sm120-sm86-sidecar-20260713.log` launch
stopped before loading weights because the initial probe treated unavailable
CUDA peer access as fatal. The retained probe records that condition and tests
the actual CUDA cross-device fallback instead.
