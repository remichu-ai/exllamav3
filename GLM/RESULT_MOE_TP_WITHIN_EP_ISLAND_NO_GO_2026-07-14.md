# MoE TP Within a Same-Process EP Island — Final NO-GO

Date: 2026-07-14 (+08)

## Decision

Do not promote MoE channel tensor parallelism inside the two-RTX-PRO-6000
same-process island for single-sequence GLM-5.2 inference on this PCIe rig.

The isolated real-weight routed-MoE component scales correctly, but the full
medium26 transformer loses to the fresh layer-split reference at both ordinary
decode and verifier width. The required non-MTP match is absent, so MTP cannot
be funded: it would add the full-MoE draft head to an already slower target
verifier.

The implementation remains an explicit research path behind
`GLM_MOE_TP_ISLAND=1` plus
`GLM/glm5_2_placement_medium26_moe_tp_island.yaml`. Defaults are unchanged.

## What was implemented

- `parallel: channels` for same-process two-device `ep` topology segments.
- Exact loaded-EXL3 channel slicing matching `LinearEXL3.tp_import_split`:
  gate/up split on intermediate outputs and down split on intermediate inputs.
- One direct-P2P flat structure-of-arrays request containing contiguous hidden
  rows, expert IDs and route weights, followed by one FP32 partial return.
- Owner-only attention, latent cache, indexer, router, shared expert, residual,
  norms and output head. There is no multiprocessing, NCCL or attention TP.
- A no-extra-owner-weight selective layout:
  - owner routed weights are stored as two packed 1,024-channel halves;
  - prefill and S1 run both local halves on independent local streams;
  - verifier widths 2-16 run the first owner half plus the peer's second half.
- Persistent independent MoE buffers for the second local half.
- Component and medium26 harness support plus an exact placement file.

## Important correctness finding: the old fused wire was strided incorrectly

The earlier whole-expert EP runtime used a row-interleaved wire with hidden-row
stride 6,184, while grouped expert GEMV assumes a contiguous 6,144-element
hidden row. S1 hid this because it has only one row; S4 corrupted rows 1-3.

The corrected flat SoA wire keeps all hidden rows contiguous, then packs IDs
and weights after them. It remains exactly one P2P copy and adds no payload.
The real-weight S4 component then reached cosine 1.0 and relative mean error
`2.02e-7` on every row. This correction is worth retaining independently of
the performance NO-GO.

## Measurements

All GPU tasks ran in tmux on physical GPUs 0 and 6, both NVIDIA RTX PRO 6000
Blackwell Workstation Edition, with direct CUDA P2P and
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

### Real-weight layer-30 component

Production 3.0bpw MUL1 weights, 256 routed experts, top-8, S4:

| path | latency per MoE layer | correctness |
|---|---:|---|
| full channels, owner | 324.365 us | reference |
| two owner halves, sequential control | 357.503 us | cosine 1.0 |
| flat-wire round trip only | 34.928 us | route metadata exact |
| owner half + peer half, overlapped | 210.283 us | cosine 1.0, relmean 2.02e-7 |

The valid component delta was `-114.081 us/MoE layer`, projecting medium26 S4
to `21.813 ms` and funding runtime integration.

Artifacts:

- `/home/remichu/logs/glm-moe-tp-island/diagnostic-s4-r3-soa.log`
- `/home/remichu/logs/glm-moe-tp-island/diagnostic-s4-r3-soa.json`

### Fresh layer-split reference

Production 3.0bpw MUL1 medium26, 32k sparse, grouped verifier MoE:

- prefill `2022.23 tok/s`
- S1 `15.219 ms / 65.71 tok/s`
- S4 `24.063 ms`
- coherent generation

### Full-medium runtime candidates

| candidate | prefill tok/s | S1 | S4 | result |
|---|---:|---:|---:|---|
| pure channel TP at every width | 2006.27 | 19.032 ms / 52.54 tok/s | 25.285 ms | fail speed and parity |
| full owner bank + duplicate owner half | N/A | N/A | N/A | owner OOM at layer 23/29 |
| no-dup selective channel TP | 1985.79 | 17.088 ms / 58.52 tok/s | 25.600 ms | final fail speed and parity |

The final run used prompt/cache `32768/33536`, chunk 2048, 8 warm and 64
measured calls, sparse gather, graph/pipeline off, and coherent 24-token greedy
generation (`unique=24`, max run 1). Frozen parity was outside bounds (S1
cosine `-0.0566`, S4 minimum `-0.2960`, zero top-32 overlap), so correctness
also did not promote.

Final artifacts:

- `/home/remichu/logs/glm-moe-tp-island/selective-32k.log`
- `/home/remichu/logs/glm-moe-tp-island/selective-32k.json`

## Why the component win disappeared

The second GPU reduces routed-expert device work, but every transformer layer
still depends on the returned partial before its next attention block can
advance. Those cross-stream and cross-device dependencies expose launch latency
that layer split normally hides with one owner stream. In the final profile,
BSM was `9.566 ms` at S4, but attention grew to `25.040 ms` during the
instrumented window. Total S4 therefore lost 6.4% to layer split despite useful
MoE overlap.

For S1, representing the full local bank as two independently launched halves
cost 12.3% end-to-end at 32k even though a short 2k smoke was faster. Keeping a
native full bank as an additional copy would restore its execution shape but
does not fit in 96 GB.

## Stop condition and reopening criteria

The user-requested contract required layer-split-class single-batch decode
without MTP and a verifier saving large enough to produce an MTP gain. The
canonical gate fails both S1 and S4 before draft cost, which is the explicit
roadblock condition. No actual MTP speed run was performed.

Reopen only with a material new primitive, such as:

- a fused cross-device routed-MoE kernel that hides request/return dependency;
- hardware/NVLink-class transport with a lower rendezvous penalty;
- a strided packed-weight kernel that can expose local channel views without
  extra launches or weight copies; or
- a cheaper draft head plus a verifier graph that changes the end-to-end cost
  model enough to fund a new gate.
