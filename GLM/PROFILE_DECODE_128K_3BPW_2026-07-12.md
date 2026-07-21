# GLM-5.2 3.0bpw MUL1 production 128k decode profile (2026-07-12)

## Outcome

The 128k decode slowdown is not one bad indexer kernel. The production profile
spends most of its avoidable time in two policies that differ from the fast 64k
profile:

1. the 128k route uses eager outer dispatch (`GLM_DECODE_SEGMENT_GRAPH=0`),
   leaving about **19.18 ms/token** of normalized host/dispatch, cross-device,
   residual, and epilog time outside the measured MLA/MoE buckets;
2. capacity policy disables the contiguous latent mirror, so paged latent-cache
   reads cost about **6.39 ms/token** normalized, versus about **1.4 ms/token**
   in the existing 64k contiguous-cache profile.

The DSA indexer is visible but is not the primary problem. Its full `pf_idx`
envelope is about **6.79 ms/token** normalized, while `idx.score + idx.topk`
is only **2.52 ms/token**. Optimizing score/top-k alone cannot recover the gap.

## Exact run

- Runtime code: production worktree commit `c0effd4`.
- Profile harness: `GLM/profile_sparse_decode.py`; the run used the same harness
  from the sibling development worktree with only the catch-all region printer
  added. That printer is now also present in this production worktree.
- Tmux: `glm-prod-128k-profile-20260712`.
- Log: `/home/remichu/logs/glm-prod-128k-region-profile-20260712.log`.
- Model: `/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1`.
- GPUs: `CUDA_DEVICE_ORDER=PCI_BUS_ID`,
  `CUDA_VISIBLE_DEVICES=0,6,7,2,1,3,4,5`; logical devices are RTX PRO 6000 x2,
  RTX 5090, RTX 4090, and RTX 3090 x4.
- Placement: `GLM/glm5_2_placement_8gpu_3bpw_128k.yaml`, exact split
  `26/24/6/5/4/4/5/4`, epilog on cuda:0; reserve
  `4,4,1,0.5,0.5,0.5,0.5,0.5`.
- Prompt/cache: 131,072 / 131,328 tokens; chunk 1,024; 4 warm tokens and 32
  requested profile tokens (31 recorded by the harness).
- Production path: corrected prefill pipeline on, pipeline graph off, segment
  sync on; sparse gather with fresh indexer; outer segment graph off; paged
  latent cache; query/key tiles 256/4,096; qsub 8; FP16 einsum/BMM; MUL1 INT8
  and bsz1 GEMV enabled; expandable allocator.

The profiled run produced **1253.92 prefill tok/s**, **104,529 ms TTFT**, and
instrumented **11.44 decode tok/s**. The clean production anchor immediately
before it was **1264.4 prefill tok/s**, **103,666 ms TTFT**, and **15.07 decode
tok/s**. Prefill reproduced within 0.8%; CUDA events slowed the profiled decode
from 66.36 to 87.42 ms/token, giving a normalization factor of `0.759093`.

Generation passed: 35 tokens, `unique=30`, `max_run=1`, decoded as:

> exact same sentence. The quick brown fox jumps over the lazy dog near the old
> wooden bridge where the river bends sharply to the south before winding
> through the valley.

## Normalized clean-wall accounting

The buckets below are non-overlapping outer regions. Nested subregions are used
only to explain their parent and are not added again.

| bucket | instrumented ms/tok | normalized clean ms/tok | clean-wall share |
|---|---:|---:|---:|
| latent projections (`lat_proj`) | 18.59 | **14.11** | 21.3% |
| MoE envelope (`tb_mlp`) | 14.21 | **10.79** | 16.3% |
| gathered attention (`pf_attn+pf_vdec+pf_oproj`) | 12.00 | **9.11** | 13.7% |
| full DSA indexer envelope (`pf_idx`) | 8.94 | **6.79** | 10.2% |
| paged latent-cache read (`lat_cache`) | 8.41 | **6.39** | 9.6% |
| host/dispatch, residual, transfers, epilog (remainder) | 25.26 | **19.18** | 28.9% |
| **total** | **87.42** | **66.36** | **100%** |

Inside the indexer, `idx.score=1.611` and `idx.topk=1.709` instrumented
ms/token, or **2.52 ms/token combined after normalization**. Inside
`lat_proj`, RoPE is the largest child (2.94 normalized ms/token), followed by
`q_abs` (2.28 ms/token). The normalized MLA+MoE leaf sum is 30.70 ms/token,
which confirms that the clean wall is not dominated by one leaf kernel.

## Why 128k regresses from 64k

The closest existing 64k eager region profile measured a 46.6 ms clean token.
The 128k clean anchor is 66.36 ms, a **19.76 ms/token** regression. The following
comparison is directional rather than a strict A/B because 64k used a contiguous
mirror while 128k uses paged cache, which is itself one of the production policy
differences being diagnosed.

| bucket | 64k clean estimate | 128k clean estimate | delta |
|---|---:|---:|---:|
| latent projections | 11.8 | 14.11 | +2.31 |
| MoE | 10.3 | 10.79 | +0.49 |
| gathered attention | 7.4 | 9.11 | +1.71 |
| DSA indexer | 5.8 | 6.79 | +0.99 |
| latent-cache read | 1.4 | 6.39 | **+4.99** |
| unattributed host/glue | 9.9 | 19.18 | **+9.28** |

The paged-cache and eager-dispatch/glue increases therefore account for about
**14.3 ms of the 19.8 ms regression**. This is why an indexer-only optimization
would attack the wrong bottleneck.

The serial layer placement is a secondary cost, not a single stalled device.
Instrumented transformer time was about 1.03 ms/layer on the two RTX PRO 6000s,
1.10 on the 5090, 1.21 on the 4090, and 1.38-1.41 on the 3090s. The 17 layers on
the four 3090 stages are roughly 35% slower per layer than the Pro layers, but
all eight stages add serially and no one tail stage dominates by itself.

## Recommended next gate

Do not start with another score/top-k microkernel. The highest-value single
experiment is an exact 128k quality-gated A/B of the already promoted outer
segment graph while retaining the paged cache and every other production
setting. The 64k same-session graph A/B recovered 38.3% decode, and the 128k
profile shows an even larger normalized dispatch/glue envelope. This remains a
candidate, not a promotion: long-context outer-graph correctness must pass
coherent generation and the existing objective quality gates.

If graphing passes, the next independent lever is reducing paged latent-cache
read cost without allocating a full 128k duplicate on the memory-tight tail
cards (for example, a capacity-safe selective/fixed mirror). Placement changes
come third and require a cache/headroom audit. Score/top-k work is lower priority
because its measured ceiling is only 2.52 ms/token.

## Follow-up: outer graph candidate

The recommended gate passed on the first exact run. Command:

```bash
bash GLM/run_3bpw_production.sh --length 131072 \
  --diagnostic-override GLM_DECODE_SEGMENT_GRAPH=1 \
  --diagnostic-override GLM_IDX_TOPK_CAPTURE_TORCH=1
```

Tmux `glm-prod-128k-outergraph-20260712`; log
`/home/remichu/logs/glm-prod-128k-outergraph-20260712.log`.

The candidate measured **1281.9 prefill tok/s**, **102,249 ms TTFT**, and
**26.25 decode tok/s** over 47 timed tokens. Generation passed with 51 tokens,
`unique=41`, `max_run=1`, and a coherent mist/ridge/fox continuation. Against
the clean production anchor, decode improved **15.07 -> 26.25 tok/s (+74.2%)**,
reducing clean decode wall from 66.36 to 38.10 ms/token (**28.26 ms saved**).
Prefill changed by +1.4%, consistent with noise and confirming that the decode
flags did not disturb the 128k pipeline.

This validates the profile diagnosis and clears the speed/capacity/short-quality
gate. Promotion still requires the planned longer natural-text replay so graph
state is exercised across substantially more decode tokens.

The longer replay then passed: **1231.6 prefill tok/s**, **106,421 ms TTFT**,
and **25.20 decode tok/s** over 255 timed tokens. Its 259-token WikiText
continuation had `unique=114` (0.440 unique ratio), `max_run=1`, and coherent
Lesnar/McMahon prose. Tmux `glm-prod-128k-outergraph-natural256-20260712`; log
`/home/remichu/logs/glm-prod-128k-outergraph-natural256-20260712.log`. This is
67.2% faster than the old 15.07 production decode anchor and clears the long
graph-state/diversity gate for promotion.

After updating the resolver, the no-override public command reproduced the win:
**1264.6 prefill tok/s**, **103,650 ms TTFT**, and **26.18 decode tok/s** over
47 timed tokens, with `unique=41`, `max_run=1`, and coherent generation. Log:
`/home/remichu/logs/glm-prod-128k-graph-final-20260712.log`. The promoted default
is **73.7% faster** than the former 15.07 anchor and saves 28.16 ms/token.
