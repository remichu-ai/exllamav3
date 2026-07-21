# Why ExLlamaV3 Native TP2x4 Is Slower Than vLLM

**Status:** closed performance investigation; full-model native TP2x4 is a
production **NO-GO** on the current eight-GPU PCIe rig.

This note exists to prevent another round of testing based only on the fact
that ExLlamaV3 and the vLLM plugin share EXL3 weight kernels. They share part of
the model math, but they do not share the execution engine around that math.

## Decision summary

Keep GLM-5.2 batch-1 ExLlamaV3 inference on the validated layer-split topology.
Do not retry full-model native TP2x4 by changing only layer counts, head splits,
native-TP environment variables, or cache bitrate.

Reopen this decision only if at least one structural condition in
[Reopening criteria](#reopening-criteria) has changed.

## What was tested

The official ExLlamaV3 `origin/master` was fetched at `26ca71a`. The cleanup
branch already contained the relevant July native-TP changes:

- worker hot-polling and faster inference-parameter transport;
- trailing-ack drain and the default removal of the forward barrier;
- sliced/elastic CPU-assisted reduction and multiple accumulator threads;
- F16C FP16 wire support; and
- mapped device aliases for registered host buffers.

The 14 upstream commits after this branch's merge base contained no newer TP
performance work. The test therefore used the current cleanup branch and its
verified SM86/SM89/SM120 extension rather than porting code unnecessarily.

The topology matched the established target-only vLLM placement:

| Serial segment | Logical GPUs | Hardware | Layers | MLA heads |
|---|---:|---|---:|---:|
| 0 | 0, 1 | RTX PRO 6000 pair | 0-46 | 32/32 |
| 1 | 2, 3 | RTX 5090 + RTX 4090 | 47-57 | 32/32 |
| 2 | 4, 5 | first RTX 3090 pair | 58-67 | 32/32 |
| 3 | 6, 7 | second RTX 3090 pair | 68-77 + epilog | 32/32 |

Important terminology: this is **four disjoint TP2 segments**, not vLLM-style
pipeline parallelism. ExLlamaV3 runs the segments one after another for a
request. It does not overlap them as four pipeline stages.

### Results

| Runtime/configuration | Context/cache | Prefill tok/s | TTFT | Decode tok/s |
|---|---|---:|---:|---:|
| ExLlamaV3 native TP2x4 smoke | 2,048 / FP16 | 302.0 | 6.783 s | 19.17 |
| ExLlamaV3 native TP2x4 gate | 16,384 / Q8 | 373.5 | 43.868 s | 15.64 |
| ExLlamaV3 validated layer split | 16,384 / production Q8 | 1,399.5 | reference | 27.29 |
| vLLM canonical target-only FULL graph | 16,384+64 | separate fixture | separate fixture | 29.3715 |
| vLLM production MTP2 | 16,384, warm prefix | 19,849 effective | 0.8248 s warm | 51.8967 emitted |

The authoritative same-runtime comparison is native TP2x4 against the
ExLlamaV3 layer-split reference: **-73.3% prefill and -42.7% decode**. The vLLM
rows explain the larger user-visible gap, but the MTP2 row is not an
apples-to-apples target-forward comparison.

Both native runs generated coherent text. This was a performance rejection,
not a correctness failure.

## “Same kernel” is only part of one token

The shared EXL3 extension accelerates packed linear and MoE weight operations.
It does not define model scheduling, inter-rank communication, CUDA graph
coverage, KV-cache access, attention execution, or speculative decoding.

At a high level, the tested ExLlamaV3 path is:

```text
main process
  -> TP workers 0/1: layers 0-46
  -> return/copy hidden state through shared-memory process boundary
  -> TP workers 2/3: layers 47-57
  -> return/copy hidden state through shared-memory process boundary
  -> TP workers 4/5: layers 58-67
  -> return/copy hidden state through shared-memory process boundary
  -> TP workers 6/7: layers 68-77 + epilog
  -> return logits to main process
```

The vLLM production path instead uses long-lived PP/TP ranks, GPU-resident
B12X transports, FULL decode graphs, and an engine capable of keeping multiple
requests or verification rows in flight. MTP2 can emit more than one accepted
token per target pass.

## Where ExLlamaV3 loses time

### 1. Full-model TP creates 156 reductions per token

Each of the 78 GLM transformer layers performs an attention-output reduction
and an MLP-output reduction. Full TP therefore performs:

```text
78 layers x 2 reductions = 156 all-reduces per target token
```

These are small latency-sensitive reductions, not one large bandwidth-friendly
transfer. Reducing the amount of matrix multiplication on each rank does not
remove their launch and rendezvous cost.

### 2. The native backend is CPU-assisted

`TPBackendNative.all_reduce()` calls `pg_all_reduce_cpu()`. Contributions are
staged through registered/pinned host memory, accumulated by CPU AVX workers,
and copied back to the GPUs. The July upstream work makes this path materially
better, but it remains a GPU-host-GPU round trip for every reduction.

This is fundamentally different from vLLM's GPU-resident B12X transport. A
small environment-variable sweep cannot remove that architectural difference.

### 3. Four TP segments are serial, not a PP scheduler

ExLlamaV3 owns four independent worker pools and swaps the active `TPContext`
before dispatching each segment. A hidden-state dependency still forces the
four ranges to run in order. There is no inter-request or microbatch pipeline
overlap across the four groups.

The current wavefront prefill scheduler is layer-split-only, so it cannot hide
the four stages during prompt processing. This explains the especially large
prefill regression.

### 4. The useful outer graphs are unavailable

The production ExLlamaV3 layer-split path can capture segmented decode work and
use the F7 wavefront prefill pipeline. Multiple TP segments cannot use those
paths. Inner attention/indexer graphs still help, but every token retains:

- Python segment dispatch;
- process-pipe commands and acknowledgements;
- worker synchronization;
- shared-memory boundary returns; and
- many individual CUDA launches.

vLLM's FULL graph removes much more of this per-token host work.

### 5. M=1 TP does not halve end-to-end layer latency

The packed weight kernel is fast, but splitting a batch-1 layer also duplicates
fixed work and launches on both ranks. Attention setup, routing, normalization,
cache handling, and collective synchronization do not shrink in proportion to
the weight shard. The slower rank in each heterogeneous pair determines when
the layer can continue.

Historical profiling already showed the same pattern on a 48-layer hybrid:
even after B12X reduced all 96 collective totals to roughly 2-4 ms per rank,
full-model decode remained 17.54 tok/s. TP attention and multiprocess/stage
orchestration, rather than raw collective bandwidth alone, were dominant.

### 6. The vLLM headline includes speculative decoding

The current 51.8967 tok/s vLLM result uses MTP2 and reports emitted tokens. It
is expected to exceed target-forward throughput when draft acceptance is good.
The canonical target-only 29.3715 tok/s result is the useful vLLM reference for
engine overhead, while the exact ExLlamaV3 layer-split 27.29 tok/s result is the
proper control for deciding whether native TP helps ExLlamaV3. It does not.

## Approaches that do not justify another full-model run

Do not reopen this investigation for any of the following alone:

- changing `EXL3_TP_SPIN_RECV`, `EXL3_TP_REDUCE_THREADS`, or the forward
  barrier flag;
- moving one or two layers between the four pairs;
- changing 32/32 attention heads to another static split;
- changing only FP16/Q8/Q6 cache storage;
- rebuilding the same native extension with a newer compiler;
- comparing vLLM MTP emitted throughput directly with ExLlamaV3 target-only;
  or
- “porting the EXL3 kernel” to ExLlamaV3—the packed kernel is already shared.

Those changes may move a result by a few percent. The measured production gap
requires an architectural change.

## Reopening criteria

Run this comparison again only after at least one of these is true:

1. Multiple TP segments support the outer decode graph, including segment
   handoffs and worker dispatch.
2. ExLlamaV3 gains real PP scheduling that overlaps independent requests or
   microbatches across the four TP groups.
3. TP-aware wavefront prefill can overlap the four TP segments.
4. A GPU-resident low-latency collective is correct and stable on every pair
   used here, including RTX 3090 and heterogeneous RTX 5090/4090 pairs.
5. The workload changes from batch-1 decode to a wide target-verification or
   batch shape where measured sharded compute savings exceed communication and
   dispatch cost in a bounded component gate.
6. A component benchmark predicts at least the measured 42.7% decode deficit
   can be recovered; a single-digit microbenchmark win is insufficient.

Any reopened comparison must first disable MTP on both runtimes, use the same
checkpoint, prompt, cache format, context, output length, and layer placement,
and report both cold prefill/TTFT and steady-state decode.

## Release implication

Keep upstream native TP support because it is useful for other models and
hardware. Do not present native TP2x4 as a recommended GLM-5.2 configuration on
this rig. The public GLM-5.2 path should continue to use the validated
layer-split production placement; the TP2x4 YAML is a negative-control fixture.

## Evidence

- 2k smoke log:
  `/home/remichu/logs/exl3-native-tp2x4-smoke-20260721.log`
- 16k Q8 log:
  `/home/remichu/logs/exl3-native-tp2x4-q8-16k-20260721.log`
- invalid multi-TP profiler attempt:
  `/home/remichu/logs/exl3-native-tp2x4-profile-512-20260721.log`
- retained configuration:
  `GLM/glm5_2_placement_3p1_tp2x4_native.yaml`
- detailed chronological record: `GLM/experiment_result.md`, entry
  `2026-07-21 14:09-14:21 +08`
- benchmark/config commit: `c54f29d`

The profiler attempt is intentionally not used for attribution: its
main-process MLA hook does not observe multi-TP worker forwards, and native TP
does not expose the NCCL event profiler. The conclusion rests on valid
end-to-end measurements plus the inspected execution path.
