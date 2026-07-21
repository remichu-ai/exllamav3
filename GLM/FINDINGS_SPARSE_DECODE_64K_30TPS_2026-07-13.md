# GLM-5.2 3.0bpw @ 64k sparse decode — the 30 tok/s push (2026-07-13 evening)

**Goal:** 30 tok/s sparse decode at 64k context on the promoted 8-GPU stack.
**Result:** 28.71 → **29.82 / 29.89 / 29.79 tok/s** (median 29.82, three fresh
processes, +3.9%), with three stacked levers and the byte-identical coherent
token stream on every run — **~0.15 tok/s (≈0.2 ms/token) short of 30**. The
host-side launch tax that motivated this push is now measured ~zero; what
remains is device work, and §5 itemizes exactly which ~0.3–1.2 ms items close
and exceed the target. Two of them (freeing the 5090's desktop VRAM, enabling
GPU perf counters for `ncu`) are user actions this session could not take.

**Commit/promotion decision (Meo, 2026-07-13):** bank the placement-independent
coalesced-state + async-staging work, but exclude the `pro27_24` placement. A
post-commit fresh-process confirmation on the prior promoted placement measured
**1696.8 prefill / 29.50 decode tok/s** with the same coherent stream, reproducing
the initial 1697.9 / 29.55 result. The 29.82 median remains a documented
experimental measurement, not the promoted serving configuration.

## 1. Baseline and conditions

| run | config | prefill | decode | quality |
|---|---|---:|---:|---|
| baseline | promoted stack (`run_3bpw_64k_baseline.sh`) | 1696.1 | **28.71** | unique=41 max_run=1 |

- Same-session A/Bs; GPUs cool; **the old day/night machine-state gap is gone** —
  the 3090 power caps were raised 220→245 W (4090 270→295, 5090 435→480) since
  07-11, and today's daytime baseline reproduces the prior *night* promoted number.
- 47 timed decode tokens, 65,536-token prompt, greedy; every run in this doc
  produced the byte-identical generation.

## 2. Where the token went (nsys, promoted stack, instrumented)

`--cuda-graph-trace=node` capture, 31 tokens (`GLM/logs/nsys_64k_graph_20260713.*`).
Median token wall 38.79 ms instrumented (28.71 tok/s = 34.83 ms clean):

| bucket | value | note |
|---|---:|---|
| device busy (8 GPUs, serial) | 33.4 ms | Pro-a 9.81, Pro-b 8.22, 5090 2.05, 4090 2.30, 3090s 2.61–3.09 |
| boundary gaps (7 segment handoffs) | 3.35 ms | host prolog between graph replays |
| NVTX prolog → first graph | 0.86 ms | CPU embedding + first staging |
| last graph → token end | 0.73 ms | epilog norm + lm_head + sample |
| token turnaround | 0.23 ms | |

Key discovery (API trace): the host launched each segment graph and then
**immediately blocked in `cudaStreamSynchronize` for that segment's entire
execution** (17 syncs/token, 24.5 ms CPU blocked). Cause: the boundary staging
copies (`block_table`/`positions`/incoming top-k) were `non_blocking=False`, and
they are enqueued on the destination stream *behind* an event-wait on the
previous segment — each blocking `copy_` therefore dragged the host through the
previous segment's full execution, and the ~0.4–0.7 ms of staging after it
landed as pure device idle at every boundary. The 260 eager per-layer state
fills cost only 0.69 ms CPU/token (why coalesced state alone is a small win).

Per-layer decode busy: **Pro ≈ 0.35–0.38 ms, 5090 ≈ 0.34, 4090 ≈ 0.46, 3090 ≈
0.63–0.65 ms** — placement moves layers between these rates 1:1.

## 3. Levers tested (all same-session, 64k, greedy, identical streams)

| run | change (stacked) | prefill | decode | Δ decode |
|---|---|---:|---:|---:|
| A | `GLM_DECODE_SEGMENT_STATE_COALESCED=1` | 1701.0 | 29.22 | +0.51 |
| B | + `GLM_SEG_ASYNC_STAGE=1` (new, this session) | 1697.9 | 29.55 | +0.33 |
| B confirm | fresh process at commit `11fe830` | 1696.8 | **29.50** | holds (within 0.2%) |
| C3 | + placement `pro27_24` (Pro-a 27 layers, 3090_d 4) | 1482.1 | **29.82** | +0.27 |
| C3 r2 | fresh process, same config | 1497.5 | 29.89 | |
| C3 r3 | fresh process, same config | 1491.7 | 29.79 | |

- **A — coalesced per-segment state (existing, was default-off):** one
  `glm_decode_state_set_many` launch per segment instead of ~260 per-layer
  fills. Was corruption-gated 10/10 at 16k on 07-10, never A/B'd at 64k/3.0bpw.
- **B — async boundary staging (`GLM_SEG_ASYNC_STAGE=1`, new):**
  `model_ls.py` staging (`block_table`, `positions`, `position_ids`, incoming
  top-k) becomes non-blocking: pinned mirrors for CPU sources, PyTorch
  cross-stream event ordering for CUDA sources, and an event-ordered pinned
  bounce replacing the blocking `.cpu()` bounce on bad-P2P pairs. Stream
  ordering is unchanged (consuming replay is enqueued later on the same
  stream); the token-end sampling sync drains every staged copy since each
  feeds a graph upstream of the epilog logits. 42/42 focused segment-graph
  tests pass in both modes.
  **Verified by re-profile** (`GLM/logs/nsys_64k_asyncb_20260713.*`, B config):
  boundary gaps **3.35 → 0.40 ms/token** (each handoff 30–90 µs), host
  blocked-sync time in the median token **24.5 → 0.00 ms**, eager launches
  260 → 22/token. The decode token is now ~95% device-busy — the host tax is
  gone; the wall is kernels + ~1.5 ms prolog/epilog.
- **C3 — placement rebalance:** moving 1 layer 3090→Pro saves ~0.29 ms/token.
  Pro-a's 27th layer fits; **Pro-b's 25th layer does NOT** (OOMs in prefill
  b12x-extend with 24–44 MiB free, even at chunk 1536).
  **Trade-off: prefill −12.6% (TTFT 39.5→44.2 s)** because prefill is
  bottlenecked by the Pro pipeline stage that just got longer. Decode-optimized
  serving may want this YAML; TTFT-sensitive serving may not.

## 4. Levers killed / sized this session

- **`GLM_GEMV_SPLIT_K` tuning on the 3090 expert GEMV: KILLED.** New microbench
  `GLM/bench_bsz1_mgemm_splitk.py` (real MUL1 weights, production shapes, fresh
  8-expert selections per call): the heuristic default is already the best of
  {1,2,4,8,16}.
- **R4 sized and confirmed real:** the bsz1 routed-expert kernel
  (`exl3_gemv_mgemm_gr`) runs at **369–439 GB/s on SM86 = 40–47% of peak**,
  vs 1250–1290 GB/s = 70–72% on the Pro (SM120). Closing even half the
  efficiency gap on the four 3090s is ≈ **1.2 ms/token (≈ +1 tok/s)**. That is
  kernel work (memory-schedule for SM86), not a knob. `ncu` on the microbench
  is the next step; the bench is ready.
- **`GLM_IDX_AMORTIZE`:** no longer exists in the codebase (stale memory).

## 5. Path to and beyond 30 tok/s (ranked)

1. ~~Re-profile the stacked config~~ — DONE: gaps collapsed to 0.40 ms/token
   total; no residual blocking op. (Note: the *pro27_24* placement OOMs under
   nsys — GPU 0 down to 89 MiB free — so that placement is memory-fragile;
   profile runs must use the default placement.)
2. **Free the 5090's desktop allocation (~2.2 GiB, user action):** the 5090
   matches Pro per-layer decode speed (0.34 ms/layer) and idles 6 layers at
   64k only because of VRAM. +1 layer 3090→5090 ≈ **+0.29 ms/token** and, unlike
   C3, it should *help* prefill balance rather than hurt it.
3. **R4 SM86 expert-GEMV kernel** (§4): ≈ +1 tok/s. Biggest single remaining
   item; needs real kernel work. Stall-level attribution is blocked on
   `ERR_NVGPUCTRPERM` — **user action:** enable GPU perf counters
   (`NVreg_RestrictProfilingToAdminUsers=0` or run `ncu` under sudo), then:
   `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD ncu
   -k regex:exl3 --launch-count 4 --section MemoryWorkloadAnalysis --section
   WarpStateStats python GLM/bench_bsz1_mgemm_splitk.py --device cuda:0`.
4. **Graph node count:** 7,064 kernels/token (~90/layer), heavy in sub-2 µs
   elementwise/hadamard launches; ~1–2 ms/token of GPU-side node overhead.
   Fusion of the norm/rope/residual chains is a longer-term item.
5. **MTP line** unchanged (~40 tok/s band if acceptance holds; see
   `GLM/PLAN_MTP_WINNING_2026-07-13.md`).

## 6. Repro

```bash
# promoted stack on the prior placement (29.50 tok/s confirmation)
bash GLM/run_3bpw_64k_baseline.sh

# individual rollbacks: set either optimization env to 0; placement is unchanged
# split_k probe:
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD \
python GLM/bench_bsz1_mgemm_splitk.py --device cuda:0
```

Logs: `GLM/logs/glm_3bpw_64k_{baseline,coalesced,coalesced_asyncstage,stack_pro2724}_20260713_*.log`
(+ `_r2/_r3` confirmations), nsys: `GLM/logs/nsys_64k_{graph,asyncb}_20260713.*`.

## 7. Code and artifacts from this investigation

- `exllamav3/model/model_ls.py` — `GLM_SEG_ASYNC_STAGE` async boundary staging
  (three helpers + four call sites; default off, blocking legacy path intact).
- `GLM/run_3bpw_64k_baseline.sh` — `GLM_64K_RESERVE`, `GLM_64K_MAX_CHUNK` env
  overrides plus promoted coalesced/async defaults, each independently
  rollbackable with `=0`.
- New committed diagnostics: `GLM/bench_bsz1_mgemm_splitk.py` and
  `GLM/run_3bpw_64k_nsys_graph.sh`. The experimental `pro27_24` placement is
  deliberately excluded; the failed `pro27_25` YAML is committed only as an
  exact negative-result record so the OOM placement is not retried.
- Quality gates run: 42/42 `tests/test_glm_decode_segment_graph.py` in both
  async modes; 6/6 full-model 64k runs coherent with byte-identical streams;
  3/3 fresh-process runs of the final config clean (no `!!!!`-class corruption).
  The focused suite was independently repeated before commit with 42/42 in
  each mode; log: `/home/remichu/logs/glm64k-async-tests-20260713.log`.
- Post-commit confirmation: `GLM/logs/glm_3bpw_64k_async_confirm_20260713_1912.log`.
