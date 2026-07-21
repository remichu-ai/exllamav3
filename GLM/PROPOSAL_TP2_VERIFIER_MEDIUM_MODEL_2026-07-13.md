# Proposal: optimize TP2 for speculative verification on the RTX PRO 6000 pair

**Date:** 2026-07-13 +08
**Status:** **PHASE-2 PERFORMANCE WORK CONTINUES; FAIR LS REBASELINED (2026-07-13)**. The
32k NaN was repaired without changing sparse attention semantics: a channel-
split MoE receive rank replayed stale routing pointers from its batch-1 internal
CUDA graph. Persistent receive buffers restore finite NCCL and native curves.
The retained b12x-one-shot + grouped-S4 TP2 stack reaches 3005.64 prefill tok/s,
55.91 S1 tok/s, and a 31.397-ms S4 target window. The b12x fused-wire change is
TP-only and improves TP2 S4 by 3.6%. However, grouped small-row MoE is general,
not TP-specific: enabling the same grouped path on LS gives 67.71 S1 tok/s and
a 24.437-ms S4 window. TP2 therefore still needs another 22.2% latency reduction
to reach optimized LS S4 parity; Phase 2 remains active on attention/orchestration.
The requested full-model 32k hybrid smoke also passes coherently at 319.00
prefill tok/s, 17.54 S1 tok/s, and 100.890 ms per S4 target window. Its prefill
pipeline was deliberately off; TP+LS pipeline correctness remains to be gated.
The current wavefront scheduler is explicitly LS-only, so enabling the env flag
would merely fall back; TP-stage support must be implemented before that gate.
**Primary objective:** determine whether two-way tensor parallelism can accelerate
GLM target-verifier forwards (`S=3`/`S=4`) enough to make speculative decoding a
production speed win, even if TP2 only reaches parity with layer split at ordinary
single-token decode (`S=1`).

## 0. Executive decision

Reopen TP, but with a narrower objective than the earlier topology study:

> Do not optimize TP2 primarily to win normal batch-1 decode. Optimize it as a
> verifier accelerator, where one target forward handles `S=D+1` rows and TP has
> more useful work per launch over which to amortize dispatch and collectives.

Use only the two RTX PRO 6000 Blackwell cards for fast iteration. The primary
fixture is a new 26-layer slice extracted directly from the production quant:

```text
/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1-medium26
```

Exact safetensors-header accounting gives 84.008 GiB for layers `0..25` plus
embedding, final norm, and LM head. That leaves about 12 GiB of a 96-GiB Pro
before cache and scratch. It is also the same layer range and epilog shape already
proven to fit on production cuda:0 at 64k. The fixture retains the production
hidden width, attention heads, MLA dimensions, 256-expert MoE, eight routed
experts per token, native full/shared indexer schedule, 3.0bpw MUL1 codebook, and
int8-GEMV path. It contains three dense and 23 sparse-MoE layers.

The obsolete pre-MUL1 2.25bpw `medium27` fixture is deliberately removed. It
must not be used as a performance proxy for this program.

The first decisive result is not a generated-token throughput number. It is the
scaling curve:

```text
LS1 versus TP2 at S=1, S=3, and S=4
```

If TP2 becomes progressively better relative to LS as `S` grows, optimize the
measured bottleneck one change at a time. If sharded MLA/MoE compute does not
scale at `S=3` or `S=4`, stop before investing in TP graphs, collective fusion,
or a full-model port.

## 1. Why this question remains open

The existing 64k hybrid study conclusively rejected the current TP runtime, but
did not measure the narrower verifier-width hypothesis.

Controlled 64k results from the production 3.0bpw MUL1 model were:

| arm | prefill tok/s | decode tok/s | clean latency | quality |
|---|---:|---:|---:|---|
| all-LS control | 1625.6 | 21.19 | 47.19 ms/token | coherent |
| TP2 `[0,48)` on the Pros + LS tail | 327.8 | 17.11 | 58.45 ms/token | coherent |

The focused profile found 96 all-reduces per token over the 48 TP layers.
Collectives cost about 4.68-5.29 ms/token and explained roughly 47% of the
11.26-ms regression. The remaining loss came from worker dispatch, ungraphed TP
execution, sharded-module overhead, a CPU-bounced TP-to-LS boundary, and placement
changes. Expert placement instead of MoE channel splitting recovered only 2.3%.

That proves that replacing NCCL alone is insufficient. It does **not** prove that
TP-sharded compute cannot scale at verifier widths:

- the study measured ordinary `S=1` decode;
- TP outer graphs were disabled;
- the TP+LS prefill wavefront was not implemented;
- the model crossed from the TP group into a heterogeneous six-GPU tail;
- no isolated `S=1/3/4` LS-versus-TP compute curve was captured.

The proposed medium-model experiment removes the tail, boundary bounce, capacity
pressure, and heterogeneous devices. It asks whether the two identical Pros can
make a full-width GLM layer faster when the verifier supplies more than one row.

## 2. Why verifier-shaped TP could win

Let:

- `S=1` be ordinary target decode;
- `S=3` be a D2 verifier window;
- `S=4` be a D3 verifier window;
- `C_LS(S)` be target-forward latency on one Pro;
- `C_TP(S)` be target-forward latency on the Pro TP2 group.

Define raw TP speedup and verifier preference as:

```text
R(S) = C_LS(S) / C_TP(S)
P(S) = R(S) / R(1)
```

`R(S) > 1` means TP2 is faster than LS at that width. `P(S) > 1` means TP2
becomes relatively more attractive as verifier width grows, even if `R(1)` is
still below one.

This is plausible because `S=3/4` gives each sharded projection and MoE kernel
more useful work per launch, while the number of layer-level collectives remains
approximately fixed. The collective payload grows with `S`, but at these widths
it remains a small hidden-state message. The balance may therefore move from
launch/dispatch dominated toward useful sharded compute.

This mechanism already has supporting evidence independent of TP. A 32k
experimental all-LS D3 run measured 33.19 tok/s versus a 27.22 tok/s non-MTP
control with `T=3.102`, a coherent stream, and a 93.5-ms window. It was not a
64k production promotion, but it proves that multi-row verifier amortization can
beat normal decode when acceptance and target-window cost align.

## 3. Production arithmetic the medium result must eventually satisfy

The confirmed production 64k non-MTP bar is 29.50 tok/s, or approximately
33.90 ms per token. Speculative decoding wins only when the complete window,
including target verification, draft work, acceptance, cache rewind, and host
bookkeeping, satisfies:

```text
W_total < T * 33.90 ms
```

For a 10% decode win:

```text
W_total < T * 33.90 / 1.10
```

Representative D2 budgets are:

| effective yield `T` | tie budget | +10% budget |
|---:|---:|---:|
| 2.40 | 81.4 ms | 74.0 ms |
| 2.60 | 88.1 ms | 80.1 ms |

The last coherent optimized 64k D2 gate had `T=2.402` and a derived total
window cost of 104.0 ms. TP must therefore remove a material fraction of the
target-forward cost; a one-millisecond collective tweak is not enough.

The medium fixture measures only target cost. It cannot provide trustworthy
draft acceptance because it is a truncated model and contains no matched MTP
component. Full-model projection must use separately measured draft and host
costs:

```text
W_projected = V_target_projected + C_draft + C_accept/rewind
throughput_projected = T_full_model / W_projected
```

Acceptance `T` must come from the full matched target/draft workload, never from
medium26 generation.

## 4. Hardware and model scope

### 4.1 Fixed hardware

Use only:

```text
CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=0,6
```

These physical devices are the two RTX PRO 6000 Blackwell cards and appear as
logical `cuda:0,1`. Keep both visible for every arm so device ordinals and driver
state remain identical. The LS reference pins the entire medium model to logical
cuda:0 and leaves cuda:1 idle; TP2 uses both.

Do not change NVIDIA `ForceP2P`/registry settings during this program. P2P and
NCCL are already functional on the pair, and driver-level changes would confound
the runtime comparison.

### 4.2 Fixture

The only performance fixture is `medium26`, extracted without requantization by:

```text
GLM/extract_glm5_2_contiguous_exl3.py
```

The selected count is evidence-based:

| retained layers | selected tensor bytes | nominal 96-GiB margin |
|---:|---:|---:|
| 26 (`0..25`) | 84.008 GiB | 11.992 GiB |
| 27 (`0..26`) | 87.523 GiB | 8.477 GiB |

Twenty-six layers preserve safer cache/scratch headroom and exactly mirror the
proven first production stage. The extracted model must preserve:

- the original layer ordering;
- the dense-to-MoE transition;
- the full/shared indexer schedule for retained layers;
- embedding, final norm, and LM head needed for a complete target forward;
- original 3.0bpw MUL1 metadata and codebooks.

The MTP component is intentionally dropped (`num_nextn_predict_layers=0`). This
program first measures target verification; draft acceptance remains a full-model
gate.

## 5. Harness design

Create one focused runner, tentatively:

```text
GLM/bench_tp2_verifier_scaling.py
```

Build it from `GLM/bench_verify_as_extend_probe.py`, which already supports a
target-only model, real sparse context prefill, `S>1` forwards, and the generic
target-verify parameter contract. Do not base it on
`bench_mtp_verify_window.py`, because medium26 has no MTP draft component.

Also create exact placements:

```text
GLM/glm5_2_placement_medium26_ls1.yaml
GLM/glm5_2_placement_medium26_tp2.yaml
GLM/glm5_2_placement_medium26_tp2_native.yaml
```

The native placement is a requested frozen backend control. It uses the same
sharding as NCCL but ExLlamaV3's shared-memory/CPU-staged all-reduce. Do not
optimize it unless the 32k curve reveals a qualitatively different mechanism.

The TP placement should use:

```yaml
segments:
  - kind: tp
    name: medium26_tp2
    devices: [0, 1]
    layers: [0, 26]
    output_device: 0
    include_epilog: true
    options:
      tp_backend: nccl
      moe_tensor_split: true
      placement_yaml: GLM/tp2_attn_equal.yaml
```

Treat this as proposed syntax until a load smoke validates it; follow the
existing committed TP placement parser if `include_epilog` must sit outside the
mapping or another field differs.

### 5.1 Canonical workload

- natural WikiText tokens;
- batch size 1;
- context 32,768 so sparse gather is active;
- cache rounded above the prompt plus all timed windows;
- prefill chunk 2,048;
- FP16 latent cache, matching the current reference path;
- fresh native full/shared indexer selection schedule;
- `S=1`, `S=3`, and `S=4` for the one-time characterization snapshot;
- at least 8 warm and 64 measured target forwards after any JIT/capture warmup;
- CUDA-event latency plus synchronized host wall time;
- p50/p95 as well as mean, because collective/worker jitter matters.

The first snapshot may measure all three widths in one planned reference run.
After that, obey the fast-iterate rule: each code change gets one canonical
verifier width plus an `S=1` canary, not a repeated width sweep. Start with
`S=3`; switch the canonical target to `S=4` only if the initial curve and the
current full-model acceptance data make D3 clearly more promising.

### 5.2 Required output from every performance run

Every run must report:

- exact model path and git state;
- physical/logical GPU mapping and names;
- exact placement YAML and TP backend;
- context, cache size, prefill chunk, warm/measured counts;
- sparse/indexer/cache flags;
- prefill tok/s and TTFT;
- ordinary `S=1` decode tok/s and milliseconds;
- target-window milliseconds for the selected `S`;
- TP all-reduce count, bytes, and time by tag/shape;
- per-rank module time split into MLA, dense MLP, routed MoE, and epilog;
- finite-logit and generation-sanity result;
- conclusion against the immediately previous best at the same setting.

This preserves the repository rule that no performance result is reported
without both prefill and decode, even while target-window latency is the primary
optimization metric.

### 5.3 Correctness contract

Medium-model text quality is only a smoke signal. Correctness gates are:

1. identical fixed teacher-forced input IDs for LS and TP;
2. all outputs finite;
3. no CUDA error, OOB, hang, or stale-cache symptom;
4. bounded final-logit metrics and strong top-k overlap;
5. same or acceptably close row-wise argmax under the documented GLM EXL3 drift
   policy;
6. for isolated sharded module tests, compare TP reduced output against the
   single-GPU module on fixed synthetic/recorded tensors before benchmarking;
7. a short non-degenerate generation sanity, interpreted cautiously because the
   fixture is truncated.

Do not demand bit-exact full-stack logits across separate prefills: GLM MoE
prefill is nondeterministic. Narrow deterministic module probes may demand exact
or tight numerical parity where appropriate.

## 6. Phased execution

### Phase 0: freeze the measurement harness

Implement only the runner and two placement YAMLs.

Required gates:

- medium26 LS load and one `S=1/3/4` target-forward smoke;
- medium26 TP2 load through NCCL;
- TP module correctness on fixed recorded inputs;
- runner prints all mandatory prefill/decode/window/profile fields;
- repeated no-change runs remain within 3% on the canonical window median.

Do not optimize runtime code until Phase 0 passes.

### Phase 1: establish the eager scaling curve

Run one immutable LS snapshot, one TP2/NCCL snapshot, and the requested
TP2/native control with graphs disabled in every arm. NCCL remains the primary
TP candidate; native distinguishes sharded-compute scaling from the current
collective backend. This isolates the real sharded-compute and collective
behavior before graph maturity differs.

Record for `S=1/3/4`:

```text
C_LS(S), C_TP(S), R(S), P(S)
```

Decompose each width into:

- MLA projections/attention/output projection;
- dense MLP;
- routed MoE including routing and expert projections;
- all-reduce and barriers;
- root/worker dispatch gaps;
- cache/indexer work.

**Phase-1 continuation gate:** continue only if at least one is true:

1. `P(3) >= 1.10` or `P(4) >= 1.10`; or
2. sharded MLA+MLP compute, excluding collectives and dispatch, is at least 20%
   faster than LS at `S=3` or `S=4`, leaving a credible orchestration target.

If neither is true, the kernels themselves do not benefit enough from verifier
width. Stop TP work and return to the all-LS verifier/kernel track.

### Phase 2: optimize the measured limiter

Choose exactly one candidate from the Phase-1 profile. Expected candidates are
listed in priority order, but the profile decides:

1. **TP worker/segment graphing.** Make target-forward dispatch graph-safe and
   fixed-shape for the canonical `S`, removing thousands of host-paced launches
   and worker gaps without changing math.
2. **Collective dispatch.** First harden the b12x one-shot eager-buffer limit so
   accepted input size cannot exceed allocated staging capacity. Then run an
   identical-topology NCCL-versus-one-shot A/B. Keep NCCL for sizes where it wins.
3. **Fewer/fused collectives.** Investigate all-reduce + residual + RMSNorm only
   if profiling gives it a multi-millisecond window ceiling. GLM currently uses
   FP32 residual streams while the b12x fused operation requires matching dtypes,
   so this is a cross-module mixed-dtype design, not a backend flag.
4. **Verifier-width TP kernels.** Specialize only a measured MLA or MoE shape
   where `S=3/4` sharding leaves poor occupancy or excessive launches.
5. **TP-aware prefill pipeline.** Build only after the verifier curve passes. It
   is required for production TTFT, but it does not answer the initial target-
   window hypothesis.

For every change:

1. run the narrow correctness gate;
2. run one canonical medium26 benchmark in tmux with a log;
3. compare with the previous best at the same `S`;
4. keep the change only if target-window latency improves without regressing
   `S=1` by more than the declared gate or harming correctness;
5. update `GLM/experiment_result.md` and commit the accepted change.

**Phase-2 success target:** reach both:

- `R(1) >= 0.95` (TP2 ordinary decode within 5% of LS); and
- `R(3) >= 1.15` or `R(4) >= 1.15` (at least 15% verifier-target win).

These are medium-model development gates, not a production promotion claim.

### Phase 3: full-model target-only gate

Port only the validated stack to the exact full 3.0bpw MUL1 hybrid placement.
First run a 32k sparse smoke, then one 64k target-only comparison against a
same-session/exact-placement all-LS control.

Required evidence:

- both prefill and `S=1` decode throughput;
- `S=3/4` target-window cost;
- coherent generation;
- TP state/indexer correctness across the TP-to-LS boundary;
- measured draft and host overhead added back into the projection;
- projected total window below the same-session break-even budget.

Do not run full speculative generation if the target-only arithmetic cannot win.

#### 2026-07-13 full-model 32k smoke

The user-requested first smoke completed on the full 3.0bpw MUL1 checkpoint with
TP2 layers `[0,48)` on the Pro pair and the remaining 30 layers plus epilog split
over the 5090, 4090, and four 3090s. It used the repaired routing buffers, packed
routing, grouped small-row S4 MoE, bounded b12x one-shot, and selective fused
wire. Results were **319.00 prefill tok/s / 102.721 s TTFT**, **57.023 ms /
17.54 tok/s at S1**, and **100.890 ms at S4**. Generation was coherent
(`unique=17`, max run 1), so the former whole-model TP corruption is fixed.

This was intentionally a pipeline-off, graph-off target-only measurement:
`GLM_PREFILL_PIPELINE=0`, `GLM_DECODE_SEGMENT_GRAPH=0`, and no contiguous latent
mirror. The 96 TP reductions per forward totaled only `2.24-3.53 ms/rank` at S1
and `1.85-3.71 ms/rank` at S4. The remaining target is the TP attention worker,
TP/LS orchestration, and sequential tail. Implement TP-stage support in the
currently LS-only wavefront scheduler before validating pipelining as a separate
TTFT lever; it cannot repair decode latency.

### Phase 4: speculative end-to-end promotion gate

Only after Phase 3 closes the arithmetic:

- use the matched production draft overlay;
- use the verifier depth selected by full-model acceptance, not medium results;
- run natural WikiText and local-Python code workloads;
- require coherent generation and stable acceptance over enough windows;
- compare against a same-session production non-MTP control;
- require at least a 5% decode win for promotion;
- require production prefill to remain within 5%, or separately fix TP-aware
  prefill before promotion;
- finish with the exact production 64k placement and memory shape.

## 7. Kill rules

Stop this program when any of the following is established:

1. TP sharded compute excluding communication is not faster at `S=3/4`.
2. `P(3)` and `P(4)` remain below 1.10 after measurement noise is bounded.
3. Removing all measured collective time still cannot project a verifier win.
4. TP correctness requires changing target semantics, stale indexer reuse, or a
   quality-unsafe graph.
5. The full model cannot fit target, cache, scratch, and draft state in the exact
   promotion memory shape.
6. Three consecutive profile-directed candidates fail the canonical medium
   target without revealing a materially new lever.

Do not respond to a kill result by sweeping TP widths, contexts, backends, or
chunk sizes. A retry requires a new mechanism such as a real fused verifier graph,
fewer collectives, or a different expert-parallel design.

## 8. Experiment and commit discipline

All runtime work is long-running and must use named tmux sessions with logs, for
example:

```bash
mkdir -p /home/remichu/logs
tmux new-session -d -s glm-tp2-med26-s3 \
  '...command... 2>&1 | tee -a /home/remichu/logs/glm-tp2-med26-s3.log'
```

Use bounded `tmux capture-pane` or `tail` checks. Do not attach for the full run.

After every smoke, correctness check, profile, or benchmark, add a complete
entry to `GLM/experiment_result.md`, including both prefill and decode when any
performance number is reported. Commit every accepted code/test/doc change.
Keep rejected experimental runtime changes out of the final tree, but retain
their commands, results, and conclusion in the experiment log so they are not
repeated.

## 9. Initial deliverables

The first implementation session should produce only:

1. `GLM/bench_tp2_verifier_scaling.py`;
2. exact LS1, TP2/NCCL, and TP2/native-control medium26 placement YAMLs;
3. one focused correctness test for reduced TP layer output at `S=1/3/4`;
4. the immutable medium26 LS/TP scaling snapshot;
5. a profile-backed decision to stop or select exactly one Phase-2 lever.

No production runtime default, full-model placement, MTP policy, or server
configuration should change during this initial phase.

## 10. Current result (2026-07-13): sparse correctness repaired; S4 verifier GO

The implementation session produced the runner, exact LS/NCCL/native/b12x
placements, focused regression coverage, the immutable LS artifact, all three TP
backend controls, a root-cause repair, and a profile-directed S4 optimization.
Commit `6c6822e` contains the Phase-0 harness; full commands, artifacts, and logs
are recorded in `GLM/experiment_result.md`.

### 10.1 Phase-0 backend comparison

The bounded 2k dense/cache-only smokes were finite and passed LS logit parity for
both TP backends:

| backend | prefill tok/s | TTFT | S=1 ms / tok/s | S=3 ms | S=4 ms | quality |
|---|---:|---:|---:|---:|---:|---|
| LS1 | 834.30 | 2454.7 ms | 13.430 / 74.46 | 19.729 | 32.697 | finite, non-degenerate |
| TP2/NCCL | 1232.45 | 1661.7 ms | 17.618 / 56.76 | 28.074 | 36.893 | parity pass, non-degenerate |
| TP2/native | 1137.77 | 1800.0 ms | 31.641 / 31.61 | 35.071 | 52.359 | parity pass, non-degenerate |

At this smoke setting NCCL had `R(1/3/4) = 0.762/0.703/0.886` and
`P(3/4) = 0.922/1.163`. Native had `R(1/3/4) = 0.424/0.563/0.624` and
`P(3/4) = 1.325/1.471`, but its larger preference ratios came from a very slow
S=1 denominator and never produced an absolute TP win. These numbers are
smoke-only because 2k is below the production sparse-gather threshold.

### 10.2 32k sparse root cause and repair

The immutable LS1 arm passed:

- **2029.51 prefill tok/s**, TTFT **16145.8 ms**;
- S=1 **14.951 ms / 66.89 tok/s**;
- S=3 **25.443 ms**;
- S=4 **42.391 ms**;
- all outputs finite and 24/24 unique generated tokens.

The first NCCL/native sparse runs did turn all logits into NaN near position
32,778, while dense/cache-only decode stayed finite. Tensor-stage tracing then
showed finite attention output and the first NaN at routed `mlp_out`. Disabling
the batch-1 bound class fixed the run; whole-expert placement also fixed it,
isolating channel-split batch-1 MoE rather than sparse MLA.

In a channel split, only the output rank computes routing. The receive rank used
fresh `selected_experts` and `routing_weights` tensors on every call, but
`BC_BlockSparseMLP`'s internal CUDA graph captures those pointers and patches
only the changing hidden-state pointer. Replay therefore read freed/stale routing
storage. Reusing the rank's preallocated `RoutingCFG` buffers fixes pointer
lifetime while preserving exact routing and the fast bound-class path.

The repaired full curves are:

| backend | prefill tok/s | TTFT | S1 ms / tok/s | S3 ms | S4 ms | quality |
|---|---:|---:|---:|---:|---:|---|
| LS1 | 2029.51 | 16145.8 ms | 14.951 / 66.89 | 25.443 | 42.391 | finite; 24/24 unique |
| LS1 + grouped small-row MoE | 1698.02 | 19297.8 ms | 14.769 / 67.71 | not measured | 24.437 | finite; unique=22, max run 1 |
| TP2/NCCL | 2950.17 | 11107.1 ms | 21.566 / 46.37 | 31.434 | 39.472 | finite; S1/S4 parity pass |
| TP2/native | 2543.81 | 12881.4 ms | 33.124 / 30.19 | 41.172 | 58.113 | finite; coherent |

NCCL wins native by `1.536x/1.310x/1.472x` at S1/S3/S4. For NCCL,
`R(1/3/4)=0.693/0.809/1.074` and `P(3/4)=1.168/1.549`, so Phase 1's verifier-
preference continuation gate passed against the original frozen LS snapshot.
The later fair grouped-MoE LS row supersedes that snapshot for judging the
combined candidate, while the original row remains the requested immutable
single-card baseline.

### 10.3 Phase-2 optimizations

The retained changes are orthogonal:

1. Pack four rows of expert IDs and routing weights into one persistent payload
   and use the native low-latency broadcast, replacing two allocations and two
   broadcasts. With NCCL reductions this reached 2943.23 prefill tok/s,
   50.31 S1 tok/s, and 37.741 ms at S4.
2. Use b12x one-shot only through a 65,536-byte cutoff and NCCL above it. The ExL
   adapter now binds b12x `max_size` to the actual eager allocation capacity;
   this avoids the former unintended 8-MiB acceptance range. The bounded policy
   reached 2988.35 prefill tok/s, 55.82 S1 tok/s, and 37.517 ms S4.
3. Keep S4 below the known fused-batch MoE cliff with
   `EXL_BSM_F_THRESHOLD=5`, and enable grouped small-row expert GEMV with
   `GLM_MTP_VERIFY_MOE_BATCH=1`. Routed-MoE time fell from about 13.4 to 7.3 ms
   across 23 layers.
4. Fuse the FP32-partial to BF16-wire conversion, two-rank one-shot reduction,
   and BF16-rounded FP32 writeback in one b12x kernel. The kernel is bit-exact
   with the existing BF16-wire semantics. It is enabled only for tensors with
   at least two rows: isolated Pro-pair probes reduced the 6,144/24,576-element
   paths from `11.62/13.19 us` to `4.97/6.84 us`, but using it at S1 regressed
   the full worker schedule. Large prefill collectives continue to use NCCL.
   The external b12x implementation is commit `f7881d9`.

The original immutable LS snapshot remains useful for historical continuity:
`2029.51` prefill tok/s, `14.951 ms / 66.89 tok/s` at S1, and `42.391 ms` at
S4. It is not the fair comparator for the combined grouped-MoE candidate.

The fair combined comparison is:

| arm | prefill tok/s | TTFT | S1 ms / tok/s | S4 ms | `R1` | `R4` | `P4` | quality |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| LS1 + grouped small-row MoE | 1698.02 | 19297.8 ms | **14.769 / 67.71** | **24.437** | 1.000 | 1.000 | 1.000 | finite; unique=22, max run 1 |
| TP2 b12x + packed routing + grouped S4 + selective fused wire | **3005.64** | **10902.2 ms** | 17.887 / 55.91 | 31.397 | **0.826** | **0.778** | **0.942** | parity pass; unique=23, max run 1 |

The selective fused wire remains a real TP optimization: it lowers the prior
grouped TP2 S4 result from `32.559` to `31.397 ms` (`3.6%`) and leaves S1 on the
legacy path. But optimized LS is faster than TP2 by 21.1% at S1 and 28.5% at
S4. Equivalently, TP2 needs a further 22.2% reduction from `31.397` to
`24.437 ms` for S4 parity. TP2 attention alone is `26.27-26.42 ms`, already
longer than the entire optimized LS window; all 52 one-shot reductions total
only `1.21-1.35 ms` per rank. The next material target is therefore TP attention
and host/multiprocess orchestration, not collective transport or MoE.

### 10.4 Current decision

The correctness blocker is closed. Keep the repaired receive-buffer logic,
packed routing, bounded b12x backend, and selective fused wire as valid TP
improvements. Retain the new fused FP32-partial/BF16-wire kernel only for multi-
row verifier tensors; S1 remains on the legacy one-shot path. Grouped small-row
MoE is a general verifier optimization and must be enabled on both LS and TP in
future comparisons. Continue Phase 2 on TP attention/orchestration before any
full-model placement decision. The b12x DMA and two-shot
collectives are not applicable to 12-48-KiB decode all-reduces. The new mixed-
dtype kernel solves the reduction conversion boundary only; existing same-dtype
fused RMSNorm still does not match GLM's FP32 residual and FP16 norm boundary.
The next implementation phase is specified in
`GLM/PLAN_TP2_BEAT_LAYER_SPLIT_2026-07-13.md`.

Retained medium26 command delta over the harness defaults:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=$PWD:/mnt/nvme2n1/gallama2/minimaxm3/b12x \
EXL_BSM_PACKED_ROUTING_BCAST=1 EXL_TP_BCAST_NATIVE=1 \
EXL_TP_B12X_ONESHOT_MAX_INPUT_BYTES=65536 \
EXL_TP_B12X_F32_BF16_FUSED=1 \
EXL_TP_B12X_F32_BF16_FUSED_MIN_ROWS=2 \
EXL_BSM_F_THRESHOLD=5 GLM_MTP_VERIFY_MOE_BATCH=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/bench_tp2_verifier_scaling.py --mode tp \
  --tp-backend b12x_oneshot --ctx 32768 --widths 1,4 \
  --warm 8 --meas 64 --max_chunk 2048 --reserve 4,4 \
  --reference /home/remichu/logs/glm-tp2-medium26/ls-32k-reference.pt
```

Fair optimized-LS comparator delta:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,6 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD \
EXL_BSM_F_THRESHOLD=5 GLM_MTP_VERIFY_MOE_BATCH=1 \
/home/remichu/miniconda3/envs/exl_glm/bin/python -u \
  GLM/bench_tp2_verifier_scaling.py --mode ls --ctx 32768 --widths 1,4 \
  --warm 8 --meas 64 --max_chunk 2048 --reserve 4,4
```
