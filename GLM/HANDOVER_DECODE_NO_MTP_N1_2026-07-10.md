# Handover: GLM-5.2 decode without MTP — N1 locally killed; validation requested

**Date:** 2026-07-10  
**Branch:** `glm5.2-mtp-allocator-fix`  
**Starting tip for the N1 gate:** `ccd1d17` (`GLM: hand over no-MTP N1 decode work`)

**Decision commit:** `6d88185` (`GLM: kill N1 megagraph after measured gate`)

**Primary design record:** `GLM/PROPOSAL_DECODE_NO_MTP_2026-07-10.md`

**Independent validation status:** **PENDING — Meo will assign another agent**

## Executive state

The original big idea is complete. Segmented sparse decode graphs are coherent and
production-default under `GLM_DECODE_SEGMENT_GRAPH=1`:

- `9b083da`: graph-safe sparse per-token cache/indexer protocol.
- `50915a8`: segmented sparse decode graphs promoted.
- `c4f345c`: per-layer `T/cs/active` staging coalesced to one update per segment.
- `fcea797`: shared segment state promoted to the production default.

The shared-state change is **not N1**. It is a small precursor that removes per-layer
staging launches while still executing one host-dispatched graph replay per GPU segment.

**N1 (whole-token multi-GPU megagraph) was not implemented or prototyped.** The required
post-shared-state profile measured only `0.242 ms/token` of total graph-to-graph boundary air,
below the `<1.0 ms/token` kill threshold. Do not implement N1 without a materially different
runtime mechanism or a new trace that exposes at least `1.5 ms/token` of removable wall.

The current action is **validate the measurement and interpretation, not implement N1**. Keep
the prototype stopped while independent validation is pending. If validation confirms the
numbers below, the kill decision stands. If it finds at least `1.5 ms/token` of genuinely
removable wall that the current analysis missed, reopen N1 and document the corrected ceiling
before changing runtime code.

## N1 final decision (2026-07-10 09:00 +08)

Trace and logs:

- `GLM/logs/nsys_n1_sharedstate_no5090_contig_16k_20260710.{nsys-rep,sqlite}`
- `/home/remichu/logs/glm-n1-shared-profile.log`
- `/home/remichu/logs/glm-n1-shared-analysis.log`

The exact no-5090 16k production profile measured `1359.9` prefill tok/s (TTFT `12.048s`),
`27.12` profiled decode tok/s, and coherent generation (`unique=12`, `max_run=1`). Median
token wall was `36.68 ms`; summed device busy was about `34.51 ms`.

Shared state did what it was supposed to do: eager kernels fell from `242` to `13` per token.
The remaining six graph-to-graph gaps were only
`0.031/0.040/0.053/0.044/0.039/0.037 ms`, or **`0.242 ms/token` total**. Boundary copy device
activity was `0.036 ms/token`; boundary copy API time was `0.096 ms/token`. Seven
`cudaGraphLaunch` calls reported `3.818 ms/token` CPU time, but that time is blocking behind
useful serialized GPU work, not extra wall: the corresponding device gaps are already bounded
at `0.242 ms`. Inter-token GPU idle was `0.151 ms`.

This fails the explicit gate. Even the generous boundary-gap-plus-inter-token-idle ceiling is
about `0.393 ms/token`, with unavoidable transfer/state work included. **N1 is killed; do not
write the C++ coordinator or raw multi-device CUDA graph.** N2/N4 placement remains deferred
until the RTX 5090 is free. The remaining credible class is kernel/placement work, especially
the SM86 tail if placement cannot move it.

## Independent validation checklist

Prefer offline validation of the existing trace; a fresh GPU run is unnecessary unless the
trace is missing, corrupt, or the capture configuration is disputed. The local trace files are
large and intentionally untracked, but they are present in this worktree.

1. Confirm code and artifacts:

   ```bash
   git show --stat --check 6d88185
   ls -lh GLM/logs/nsys_n1_sharedstate_no5090_contig_16k_20260710.{nsys-rep,sqlite}
   sha256sum GLM/logs/nsys_n1_sharedstate_no5090_contig_16k_20260710.{nsys-rep,sqlite}
   ```

   Expected SHA256:

   - `.nsys-rep`: `af8a3ae812acb2628e3f286e553f54693d6b9089e8005c7cc16d974baa873ab6`
   - `.sqlite`: `c4253b793d6078d34b89d2d9051b48d944e7154e11f844e9cbab89842ea058b5`

2. Re-run the committed analyzer without modifying the trace:

   ```bash
   /home/remichu/miniconda3/envs/exl_glm/bin/python -m py_compile \
     GLM/analyze_nsys_sqlite.py
   /home/remichu/miniconda3/envs/exl_glm/bin/python \
     GLM/analyze_nsys_sqlite.py \
     GLM/logs/nsys_n1_sharedstate_no5090_contig_16k_20260710.sqlite \
     | tee /tmp/n1-independent-analysis.log
   ```

3. Check that the output independently reproduces all decision-critical values:

   - `11` measured `decode_tok` ranges; mean/p50 wall `36.88/36.68 ms`;
   - seven graph replays and `13` eager kernels on the median token;
   - boundary gaps `0.031/0.040/0.053/0.044/0.039/0.037 ms`;
   - total boundary gap `0.242 ms/token`, copy busy `0.036 ms`, copy API `0.096 ms`;
   - `cudaGraphLaunch` CPU time `3.818 ms/token` over seven calls;
   - inter-token GPU idle `0.151 ms`.

4. Audit the interpretation, not only the printed values:

   - verify segment spans use graph-node kernels (`graphId IS NOT NULL`) on devices `0..6`;
   - verify each boundary is measured from graph `i` device end to graph `i+1` device start;
   - verify eager kernels are those with `graphId IS NULL` inside `decode_tok`;
   - verify boundary memcpy API correlations are de-duplicated when one peer operation emits
     activity records on both devices;
   - do **not** add `cudaGraphLaunch` CPU duration to device gap duration: the API calls block
     behind useful serialized GPU work, and the device timeline directly bounds wall air;
   - check whether any omitted host-only interval could realistically be removed by the
     proposed coordinator. The recorded GPU-idle ceiling is `0.242 + 0.151 = 0.393 ms/token`.

5. Record one of these outcomes in this file and `GLM/experiment_result.md`:

   - **VALIDATED:** raw trace and independent calculation agree; retain the N1 kill.
   - **REOPEN:** identify the exact missed interval and show `>=1.5 ms/token` removable wall;
     only then prototype behind `GLM_DECODE_TOKEN_MEGAGRAPH=1`.

If a fresh profile is required, use the exact production configuration under tmux, keep GPU 7
out of `CUDA_VISIBLE_DEVICES`, log output, and add both prefill/decode plus generation quality
to `GLM/experiment_result.md`. Do not stop or alter tmux session `quant`.

## Latest quality-gated numbers (RTX 5090 excluded)

Model: `/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0`  
GPU mask: `CUDA_VISIBLE_DEVICES=0,6,2,1,3,4,5`  
Placement: `GLM/glm5_2_placement_7gpu_no5090_2p25.yaml` (`27/32/6/4/3/3/3`)  
16k reserve: `16,16,5,2,2,2,2`; 32k reserve: `8,8,4,1.5,1.5,1.5,1.5`

| path | prefill tok/s | TTFT | decode tok/s | correctness |
|---|---:|---:|---:|---|
| 16k segment graph + contig, legacy per-layer state | 1228.9 | 13.332s | 28.27 | coherent, unique=41, max_run=1 |
| 16k segment graph + contig, shared state (reverted) | 1209.7 | 13.544s | **28.65** | single-run coherent; later flaky stress failed |
| 32k eager actual sparse gather | 1411.6 | 23.214s | 18.32 | coherent |
| 32k segment graph actual sparse gather | 1401.8 | 23.376s | **20.38** | coherent, unique=39, max_run=1 |

The 16k shared-state result is `+1.3%` / about `0.47 ms/token` over legacy staging.
It was later rolled back after silent `!!!!` corruption reproduced in 2/5 stressed fresh
processes. Per-layer staging is the production default; shared state is diagnostic opt-in
with `GLM_DECODE_SEGMENT_STATE_SHARED=1`. See the 10:41 experiment entry.

The explicit contiguous latent cache remains opt-in for single-sequence serving:
`GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1` (about 1.39 GiB extra at cache size 16,640).

## What the last profile established

Trace:

- `GLM/logs/nsys_n5_no5090_postgraph_contig_16k_20260710.nsys-rep`
- `GLM/logs/nsys_n5_no5090_postgraph_contig_16k_20260710.sqlite`
- text log: `/home/remichu/logs/glm-n5-postgraph-profile.log`

This trace predates shared-state promotion but already has coherent outer segment graphs and
the contiguous cache:

- profiled decode: `26.71 tok/s`; per-token NVTX wall `37.44 ms`.
- median summed device busy: about `34.76 ms`; total observed air about `2.7 ms/token`.
- median token: seven device segment replays, `242` eager kernel launches, and `281`
  memcpy activities.
- the 242 eager launches led to shared scalar staging; the full A/B showed only
  `0.47 ms/token` real wall savings.
- N5 MLA rope/norm/post-projection fusion was killed: attributable remaining work was
  only about `0.8-1.0 ms/token`, below its `1.5 ms/token` kill criterion.

The newer shared-state trace resolved the earlier inference: only `0.242 ms/token` of
graph-to-graph boundary air remains, not the estimated `2.2 ms/token`. See the N1 final
decision and independent-validation checklist above.

## N1 definition

N1 means one whole-token coordinator for all LS segments:

```text
segment graph 0 -> handoff -> segment graph 1 -> ... -> segment graph 6 -> epilog
```

Today `Model_Segmented.forward` invokes each LS segment separately; each segment calls
`forward_ls`, which stages state, copies the input into a static buffer, and calls its own
`torch.cuda.CUDAGraph.replay()`. N1 should collapse the host-visible sequence into one replay
or one C++/CUDA coordinator launch while preserving cross-device ordering and the targeted
CPU-bounce boundary.

Relevant code:

- `exllamav3/model/model_segmented.py`: segmented forward loop and boundary transfers.
- `exllamav3/model/model_ls.py::_forward_ls_graph_core`: per-device graph cache/capture/replay.
- `exllamav3/model/model_ls.py::_decode_graph_set_per_token`: production shared scalar staging.
- `exllamav3/modules/mla.py::_segment_graph_bind_shared_state`: fixed-address state aliases.
- `exllamav3/exllamav3_ext/glm_idx.cu::glm_decode_state_set`: one update kernel per segment.

PyTorch `torch.cuda.CUDAGraph` capture is device-local in the current implementation. Do not
assume wrapping the Python segment loop in another `torch.cuda.CUDAGraph` will work. Likely
implementation families are:

1. a C++/CUDA coordinator that launches the existing per-device graph execs and records/waits
   cross-device events around handoff copies; or
2. lower-level CUDA graph construction with graph nodes for per-device child graphs/copies,
   if the runtime and PyTorch-owned graph handles permit it safely.

The `cuda:1 -> cuda:2` logical boundary currently needs
`GLM_BAD_P2P_CPU_BOUNCE_PAIRS=1:2`; N1 must preserve that CPU-staged transfer unless a fresh
probe proves direct P2P safe. A multi-device graph that silently changes this boundary is not
correct merely because it runs.

## Completed N1 sequence (historical procedure and result)

### 1. Re-profile the current production default (completed)

Use the same no-5090 16k graph+contiguous stack with production per-layer state. Run in tmux
and log it. Keep the profile short (`n_warm=2`, `n_meas=12`, warm job 4), export sqlite, and
analyze with `GLM/analyze_nsys_sqlite.py`.

The command shape is the 2026-07-10 08:38 experiment entry, with:

```text
CUDA_VISIBLE_DEVICES=0,6,2,1,3,4,5
GLM_DECODE_SEGMENT_GRAPH=1
GLM_DECODE_SEGMENT_GRAPH_SEGMENTED=1
GLM_MLA_SINGLE_SEQ_CONTIG_CACHE=1
# Leave GLM_DECODE_SEGMENT_STATE_SHARED unset (production per-layer staging)
--placement_yaml GLM/glm5_2_placement_7gpu_no5090_2p25.yaml --tensor_p
--length 16384 --n_warm 2 --n_meas 12 --warm_new_tokens 4 --max_chunk 2048
--reserve 16,16,5,2,2,2,2 --sparse
```

Record both prefill and decode plus generated quality in `GLM/experiment_result.md`.

From the trace, directly measure:

- end of segment graph `i` to start of segment graph `i+1` for all six boundaries;
- total CPU time in `cudaGraphLaunch` and boundary `cudaMemcpyAsync` calls per token;
- epilog end to next-token prolog start;
- new eager launch count after shared staging;
- whether the sum of removable boundary/replay gaps is at least `1.5 ms/token`.

### 2. Go/no-go gate (failed; N1 killed)

- **Proceed with N1** if removable replay/handoff air is at least `1.5 ms/token`; target
  `<=33.3 ms/token` / `>=30 tok/s` from the current `28.65` result.
- **Kill N1** if removable air is below `1.0 ms/token` or most handoff time is unavoidable
  PCIe/CPU-bounce transfer latency rather than host dispatch.
- Between `1.0-1.5 ms`, prototype only the lowest-risk C++ coordinator; do not begin manual
  raw CUDA graph construction without a measured ceiling.

### 3. Prototype narrowly (not run because the gate failed)

Had the gate passed, model math, cache layout, placement, top-k policy, and sampling were to
remain unchanged in the N1 A/B.
The first prototype should be behind `GLM_DECODE_TOKEN_MEGAGRAPH=1`, default off, with the
existing Python/per-segment route as rollback. Add counters proving one coordinator call per
token and the expected segment order.

Gate on the no-5090 exact 16k placement first:

- both prefill and decode throughput;
- coherent greedy generation (`unique` high, `max_run=1`);
- no stale cache-row/position behavior past 50 generated tokens;
- no CUDA graph, event, P2P, or CPU-bounce errors.

Only after a coherent >=5% win should N1 get a 32k actual sparse-gather gate.

## Do not redo / deferred

- **Do not call shared scalar staging N1.** It is complete and production-default.
- **Do not redo N5 fusion** without a new profile showing >=1.5 ms/token attributable work.
- **Do not try `GLM_IDX_AMORTIZE=4` under outer segment graphs** as currently implemented;
  outer graphs intentionally bypass host-controlled amortization to avoid freezing branches.
- **Do not resume MTP speed work**; current full-MoE draft head is not a production speed win.
- Placement N2/N4 is explicitly deferred until the RTX 5090 is free, per Meo.
- Keep GPU 7 out of all N1 work while tmux session `quant` is using it. Do not stop or alter
  that quantization job.

## Working-tree warning

At handoff time the repo contains Meo's unrelated modified
`GLM/quantize_glm5_2_full_4.0bpw_mul1_hq8_2xrtx6000.sh` plus many untracked logs and an
untracked MTP handover. The two local N1 trace files are also intentionally untracked because
they are large; preserve them for independent validation. Commit only files changed for N1
work.
