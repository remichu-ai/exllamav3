# Two-PRO SM120 P2P expert-parallel feasibility result

**Decision: PROCEED to a bounded runtime prototype. This is not a production
promotion.**

## Question

Can the failed asymmetric MoE-sidecar design become useful when the attention
owner and expert peer are both RTX PRO 6000 Blackwell cards with direct CUDA
P2P, rather than an SM120 owner and non-P2P SM86 sidecars?

## Topology and method

- Physical GPUs: `CUDA_VISIBLE_DEVICES=0,6`, both NVIDIA RTX PRO 6000
  Blackwell Workstation Edition, SM120.
- `torch.cuda.can_device_access_peer` is true in both directions. `nvidia-smi
  topo -m` reports `NODE`, not NVLink.
- Model weights: production GLM-5.2 3.0bpw MUL1 quant.
- Real layer-30 routed-MoE gate/up/down weights and production grouped EXL3
  routed GEMV kernels.
- The primary retains one contiguous expert range, sends one FP16 hidden batch
  plus the full Top-8 table and weights to the peer, overlaps local and peer
  expert work, then receives one BF16 accumulated hidden row per input row.
- The decisive run loaded all 256 experts and assigned static ranges
  `[0,128)` / `[128,256)`. Non-owned routes are skipped inside the grouped
  kernel; there is no host route-packing loop.

The probe includes both P2P transfers, actual static routing imbalance, expert
compute, BF16 return conversion, and owner-side accumulation. It excludes the
full module/runtime integration, producer-event dependency from the preceding
owner kernels, and the rest of the transformer graph.

## Results

| width | all 8 local | static EP E2E | delta/MoE layer | projected medium-26 | gate |
|---|---:|---:|---:|---:|---|
| S1 | 97.575 us | 85.426 us | -12.148 us | 14.490 ms | pass (`<=15.507`) |
| S4 | 397.396 us | 218.217 us | -179.179 us | **20.316 ms** | pass (`<=23.2`) |

The direct P2P exchange-only round trip was `35.25 us` at both widths. Natural
route statistics were:

- S1: local/peer `4.14/3.86`, mean critical side `5.14`, maximum `8`.
- S4: local/peer `3.9675/4.0325`, mean critical side `5.1025`, maximum `8`.

Thus the result survives the expected static-partition imbalance. An earlier
ideal fixed 4+4 run independently measured S4 `391.260 -> 206.545 us` and
projected `20.189 ms`, close to the realistic result.

## Correctness

The combined result was compared with all eight routes executed locally:

| width | finite | cosine | relmean | max abs |
|---|---|---:|---:|---:|
| S1 | yes | 0.99999958 | 0.00081325 | 0.00182283 |
| S4 | yes | 0.99999923 | 0.00102593 | 0.00194347 |

The small drift is expected from returning the peer partial in BF16 before the
owner accumulation.

## Interpretation and next gate

Unlike SM120-to-SM86 sidecars, this topology removes CPU-bounced transport and
does not pay a slower remote expert kernel. It also targets the structural gap
left by failed TP P1: it removes the attention all-reduce without duplicating
head-dependent MLA work.

The component result funds exactly one runtime prototype on the medium-26
fixture:

1. one PRO owns full MLA/DSA and experts `[0,128)`;
2. the peer owns experts `[128,256)` and uses a persistent device stream;
3. one P2P dispatch/combine per MoE layer; no attention collective;
4. run the canonical 32k sparse gate with prefill, S1/S4, correctness, and
   coherent generation.

Do not claim a speed win until that full gate reports both prefill and decode.
The component projection can still be defeated by runtime integration,
per-layer stream/event dependencies, placement memory, or lost host run-ahead.

## Artifacts

- Probe: `GLM/probe_moe_ep_island_two_gpu.py`
- Ideal log/JSON: `/home/remichu/logs/glm-propro-ep-lb-20260714.{log,json}`
- Static log/JSON: `/home/remichu/logs/glm-propro-ep-static-20260714.{log,json}`
