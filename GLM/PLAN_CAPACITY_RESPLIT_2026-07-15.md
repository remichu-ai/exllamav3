# Capacity re-split: trade ~2% B1 decode for VRAM/cache headroom (2026-07-15)

## Decision context

The inter-request pipeline Phase 0 gate (commit `1d4d99d`, entries dated
2026-07-15 21:11-22:33 in `GLM/experiment_result.md`) is a **NO-GO**, so the
current placement will keep serving B1/B4 as-is. The owner has decided to
accept a small B1 decode regression in exchange for more even VRAM and a
larger cache/workspace budget. This document specifies that re-split for an
implementing agent.

## Baseline

Placement `GLM/glm5_2_placement_8gpu_3p1_q8_256k_fast.yaml`
(`25/23/7/5/5/5/5/3`, epilog on cuda:0), mask
`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6,7,2,1,3,4,5`,
3.1bpw HQ8 model, Q8 133,120 cache — exactly the Phase 0 configuration in
`GLM/run_profile_inter_request_pipeline_decode.sh`.

Measured after-load free VRAM from the final creative Gate 0 run
(`glm-irpipe-phase0-creative-final-r2`):

| logical | GPU        | layers      | free MiB | note                    |
|---------|------------|-------------|---------:|-------------------------|
| cuda:0  | PRO 6000   | 25 + epilog |   10,973 |                         |
| cuda:1  | PRO 6000   | 23          |    9,667 |                         |
| cuda:2  | RTX 5090   | 7           |    3,552 | **low-water 416 MiB**   |
| cuda:3  | RTX 4090   | 5           |    4,672 |                         |
| cuda:4  | RTX 3090   | 5           |    4,858 |                         |
| cuda:5  | RTX 3090   | 5           |    4,858 |                         |
| cuda:6  | RTX 3090   | 5           |    4,765 |                         |
| cuda:7  | RTX 3090   | 3           |   12,424 | most slack              |

Per-layer footprint inferred from the 5-vs-3-layer 3090 delta and PRO 6000
usage: **~3.4-3.8 GiB/layer** (weights + cache share + slabs) at this quant
and cache size. lm_head at hq8 is ~1 GiB.

The binding device is the 5090 (cuda:2). MLA latent cache itself is cheap
(~0.65 KB/token/layer; the whole 133k cache is ~7 GiB rig-wide); the real
capacity eaters are per-request indexer/workspace slabs that scale with max
context — a 256,256 cache OOMed during Phase 0 while 133,120 passed.

## Target placement

Move two layers onto the roomy final 3090 and the epilog onto the 5090:

- cuda:0 gives up 1 layer (25 → 24) **and** the epilog. Taking the layer
  from cuda:0 rather than cuda:1 is deliberate: cuda:0 front+epilog is the
  largest GPU stage (14.4-15.0 ms/token) and the pipeline NO-GO's second
  ceiling; shrinking it costs nothing extra here and keeps the pipeline
  reopening option warmer.
- cuda:2 (5090) gives up 1 layer (7 → 6) and takes the epilog
  (`include_epilog: true`). The 5090 has PRO-6000-class bandwidth, so
  lm_head stays fast; net VRAM on the 5090 is −1 layer + lm_head ≈ +2.6 GiB
  free.
- cuda:7 grows 3 → 5 layers, absorbing both moves through the contiguous
  tail (the same boundary-shift mechanism as
  `glm5_2_placement_8gpu_3p1_q8_256k_l2.yaml`).

New split `24/23/6/5/5/5/5/5` (sums to 78). Create as a **new** file
`GLM/glm5_2_placement_8gpu_3p1_q8_capacity_resplit.yaml` — do not edit the
existing production YAML:

```yaml
# GLM-5.2 EXL3 3.1bpw HQ8 MUL1 Q8 capacity re-split (2026-07-15).
#
# Trades ~2% B1 decode for VRAM headroom on the binding RTX 5090 and evens
# the tail. Derived from glm5_2_placement_8gpu_3p1_q8_256k_fast.yaml:
# cuda:0 donates one layer + the epilog, the 5090 donates one layer and
# hosts the epilog, the final 3090 grows 3 -> 5 layers.
#
# Launch mapping:
#   CUDA_DEVICE_ORDER=PCI_BUS_ID
#   CUDA_VISIBLE_DEVICES=0,6,7,2,1,3,4,5
segments:
  - {kind: ls, name: rtx6000_a, devices: [0], layers: [0, 24]}
  - {kind: ls, name: rtx6000_b, devices: [1], layers: [24, 47]}
  - {kind: ls, name: rtx5090,   devices: [2], layers: [47, 53], include_epilog: true}
  - {kind: ls, name: rtx4090,   devices: [3], layers: [53, 58]}
  - {kind: ls, name: rtx3090_a, devices: [4], layers: [58, 63]}
  - {kind: ls, name: rtx3090_b, devices: [5], layers: [63, 68]}
  - {kind: ls, name: rtx3090_c, devices: [6], layers: [68, 73]}
  - {kind: ls, name: rtx3090_d, devices: [7], layers: [73, 78]}
```

### Fallback variant (max 5090 headroom)

If the goal shifts to maximum cache and the ~1 GiB lm_head spend on the 5090
matters, keep the epilog on cuda:0 (`include_epilog: true` back on
`rtx6000_a`, same transformer boundaries as above). The 5090 then frees the
full ~3.6 GiB instead of ~2.6.

## Projected effect (verify, do not assume)

| device | before free | after free (est.) |
|--------|------------:|------------------:|
| cuda:0 | 10,973 | ~15,300 (−1 layer, −epilog) |
| cuda:2 (5090) | 3,552 | ~6,100 (−1 layer, +lm_head) |
| cuda:7 | 12,424 | ~5,100 (+2 layers) |
| others | ~4,700-9,700 | unchanged |

- New binding devices become the 5-layer 4090/3090 tails at ~4.7-5.1 GiB.
- Expected B1 decode cost: two fast-device layers (~0.5 ms each on
  PRO 6000/5090) become 3090 layers (~1.05 ms each) → ~+1 ms serial W →
  **~−2% B1 decode** (e.g. ~19.9 → ~19.5 tok/s at 33k sparse context).
- Layer 47-55 boundary shifts change which devices host full-indexer layers
  (21 exist; see the l2 YAML note about layer 54's ~125 MiB sidecar). Expect
  small per-device deltas beyond the whole-layer estimate.

## Cheap companion lever (do first or alongside)

Free the 5090's **2.2 GiB desktop allocation** (move the display off it).
This is a known lever from the 3.0bpw roadmap, costs zero speed, and nearly
matches the re-split's net gain on the binding device by itself.

## Validation gates (all mandatory, in order)

1. **Placement sanity — the silent-misplacement trap.** Launch with the new
   YAML **and `--tensor_p`**. Verify per-GPU memory against `nvidia-smi`
   matches the intended split, and run the eager NLL check: expect ~2.2;
   ~12 means the model was silently mis-placed and every downstream number
   is invalid.
2. **Correctness.** Greedy generation on both standard fixtures (code +
   creative), 128+ tokens: coherent, no repeated-token runs, no `!!!!`
   corruption, no CUDA errors. A speed result without a correctness note is
   not reportable.
3. **A/B speed.** Same env/model/cache as the Phase 0 runs
   (`GLM/run_profile_inter_request_pipeline_decode.sh` header), old vs new
   YAML, fresh process each: prefill tok/s, TTFT, B1 decode tok/s. Accept up
   to ~3% B1 decode regression; more than that, stop and report — a bigger
   loss means a boundary landed somewhere unexpected.
4. **VRAM.** Record after-load free per device **and decode low-water**
   (the 5090 previously bottomed at 416 MiB while showing 3.5 GiB
   after-load; after-load alone is not evidence of headroom).
5. **Cache growth.** Only after 1-4 pass, step the Q8 cache up from 133,120
   (e.g. 163,840 → 196,608 → …) and repeat gates 1, 2 and the low-water
   check at each step. Stop at the last size with ≥512 MiB decode low-water
   on every device.

Log every run in `GLM/experiment_result.md` per the log's required format.

## Stop rules

- Eager NLL sanity fails → fix placement before anything else.
- B1 decode regression exceeds ~3% → stop, report, do not sweep further
  placements to chase it back.
- Any correctness symptom (repeats, NULs, degenerate output) → the
  placement is rejected regardless of VRAM gains.
- Do not combine this change with other experimental env toggles in the
  same A/B; one variable at a time.
