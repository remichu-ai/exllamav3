# Plan — Make GLM-5.2 MTP a production speed win with a full-segment verifier graph

**Date:** 2026-07-12 +08  
**Status:** completed 2026-07-13; 32k Gate D NO-GO, graph killed by predeclared condition
**Priority:** highest-value remaining GLM decode lever  
**Production target:** GLM-5.2 3.0bpw MUL1, sparse 32k/64k, single-user decode  
**Start the next session here:** read this file, then the evidence files in §11. Do not
restart from the older TV-graph designs.

**Final outcome (2026-07-13):** the complete S=4 implementation passed the hard
4k exact gate across 2,056 tensors and 3,144 values for capture and pure replay.
It improved the 4k verifier window `96.0 -> 89.0 ms`, but failed the decisive
32k sparse gate: eager D3 was `26.91 tok/s`, T=2.865, `106.5 ms/window`; the
full graph was `21.68 tok/s`, T=2.406, `110.9 ms/window`, coherent. Because the
bit-exact, debug-off, one-range-per-device graph remained slower than eager, the
permanent kill condition in §6 applies. Gate E was not run. Keep eager MTP at
32k and reopen only for a materially cheaper verifier/draft head or a different
homogeneous topology.

---

## 0. Executive decision

MTP itself is not a failed feature. It is already a measured sparse 32k speed win:

| workload | non-MTP | best eager MTP | gain | quality |
|---|---:|---:|---:|---|
| natural WikiText, D3 | 18.22 tok/s | 25.53 tok/s | **+40.2%** | coherent |
| local Python code, D3 | 19.29 tok/s | 29.28 tok/s | **+51.8%** | coherent |

The failure was narrower:

1. generic eager MTP did not beat the promoted 64k production graph bar;
2. the verifier graph we built was fragmented and slower than eager;
3. 64k MTP target prefill could not use the production graph-off pipeline cleanly.

Discarding the old graph implementation was correct. Concluding that verifier graphs in
general cannot help was too broad. The next implementation must copy the important shape
of SGLang Spec V2: a fixed-row complete target-verification graph, not another graph of only
the easy/shared portions.

**Objective:** build a bit-exact S=4 whole-segment target-verifier graph, retain the matched
MUL1/FP16-fusion draft overlay, and separate target prompt prefill from draft seeding.

**Realistic production target:** **35–42 decode tok/s at 64k**, with production-like
**1,500+ prefill tok/s** and coherent generation. Stretch: 45–50 decode tok/s. Do not use
SGLang's reported 51→95 tok/s as an apples-to-apples target for this heterogeneous rig.

---

## 1. What the SGLang result actually teaches us

Reference setup supplied by Meo:

- `voipmonitor/sglang:cu130`
- `festr2/GLM-5-NVFP4-MTP`
- eight homogeneous RTX PRO 6000 Blackwell GPUs, pure TP8
- `SGLANG_ENABLE_SPEC_V2=True`
- `--speculative-num-steps 4`
- `--speculative-num-draft-tokens 6`
- `--speculative-eagle-topk 1`
- complete BF16 layer-78 MTP block (~19.9 GB)
- full target-verify and draft CUDA graphs

Source audit:

- Exact Docker profile:
  <https://github.com/voipmonitor/blackwell-llm-docker/blob/97ac4992fece5746dbb030fb9e99f4352da3d266/profiles/glm5-nvfp4.sh>
- SGLang target graph selects `TARGET_VERIFY` and sets its static row count to
  `speculative_num_draft_tokens`:
  <https://github.com/voipmonitor/sglang/blob/260194aafb4f90b948140acce4a83b925fe78df3/python/sglang/srt/model_executor/cuda_graph_runner.py#L550-L581>
- Spec V2 prepares and executes the complete target verify batch through that graph:
  <https://github.com/voipmonitor/sglang/blob/260194aafb4f90b948140acce4a83b925fe78df3/python/sglang/srt/speculative/eagle_worker_v2.py#L741-L800>
- The model card confirms that its entire MTP layer is BF16 and is about 19.9 GB:
  <https://huggingface.co/festr2/GLM-5-NVFP4-MTP/blob/3b8ebac5efc817ed94eb090f7be6e4548c3c6d99/README.md>

The important mechanism is **not** `NCCL_GRAPH_FILE`; that is NCCL topology tuning. The MTP
mechanism is the complete fixed-shape target/draft CUDA graph.

The published 51→95 claim is useful architectural evidence but is missing prompt/context
length, TTFT, acceptance length, sampling settings, decode-token count, and run count in the
linked repository/model card. Do not record it as a project baseline.

The exact SGLang setup also cannot be reproduced directly on this rig:

- its model files total ~460.8 GB (~429 GiB), including the BF16 draft block;
- this machine has ~343 GiB physical VRAM across mixed GPUs;
- SGLang uses eight identical 96 GB Blackwells and pure TP8;
- this project uses 2×6000 Pro + 5090 + 4090 + 4×3090 with an all-layer-split placement;
- prior pure uneven TP8 ExLlamaV3 probes were slow, OOM-prone, or quality-bad.

Therefore copy the **graph structure**, not the exact deployment or absolute throughput.

---

## 2. Why the removed Route-1 graph does not falsify this plan

The removed `GLM_MTP_TV_SEGMENT_GRAPH` candidate was bit-exact after its capture-window
repair, but it was deliberately partial:

- all 21 full-indexer layers stayed eager at the live context length;
- only the 57 following/shared-indexer layers were graphed;
- cuda:0/1 each replayed six graph ranges per window;
- cuda:2–7 each replayed two graph ranges per window;
- every graph break reintroduced Python dispatch, state binding, and graph-launch costs.

Measured clean 4k D2 result:

| arm | T | window | decode |
|---|---:|---:|---:|
| eager MTP | 1.969 | 87.2 ms | 22.58 tok/s |
| partial Route 1 | 1.803 | 92.0 ms | 19.59 tok/s |

The graph added ~4.8 ms/window even before acceptance variance. Removing it was correct.

The missing experiment is a **complete contiguous device-segment graph that includes the
full-indexer layers and their fixed-capacity top-k**, using the machinery already promoted
for the S=1 production decode graph. That should reduce the verifier to approximately one
graph replay per device segment per window, plus the required inter-device handoffs.

Do not restore the removed implementation from history and tune its allowlists. Reuse only
its lessons and the exact-parity harness methodology.

---

## 3. Production inputs to preserve

Target model:

```text
/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1
```

Matched draft overlay:

```text
/mnt/nvme2n1/gallama2/models/GLM-5.2-MTP-exl3-3.0bpw-mul1-fp16-fusion
```

Placement:

```text
GLM/glm5_2_placement_8gpu_3bpw_64k.yaml
physical CUDA mask: 0,6,7,2,1,3,4,5
layer split: 26/24/6/5/4/4/4/5, epilog on cuda:0
reserve: 4,4,1,0.5,0.5,0.5,0.5,0.5
```

Keep:

- `EXL3_INT8_GEMV=1`
- generic verify (`GLM_MTP_GENERIC_VERIFY=1`, `GLM_MTP_TV_EXTEND=1`)
- grouped small-S verifier MoE (`GLM_MTP_VERIFY_MOE_BATCH=1`)
- cached speculative rewind callbacks
- `GLM_MTP_FAST_ACCEPT=1`
- full-score S-row indexer where its static shape is valid
- sparse gather at 32k+
- the native 21-full/57-shared indexer schedule
- exact placement and same-session A/B discipline

The draft overlay already recovered acceptance. Do not begin with draft retraining, a BF16
draft, or another quant sweep. Its measured pooled D2 T was 2.587 on WikiText and 2.672 on
code at 64k. Acceptance is sufficient to fund verifier-forward work.

---

## 4. Implementation design: S=4 whole-segment target verifier

### 4.1 Shape and terminology

- `D` = number of draft tokens requested.
- `S = D + 1` = rows passed through the target verifier, including the current/bonus row.
- Implement **D3 / S=4 first** because it is the measured 32k sweet spot after setting
  `EXL_BSM_F_THRESHOLD=5`.
- Graph keys must include at least device segment, `S`, cache/layout mode, and any kernel
  policy that changes the captured graph.

### 4.2 Required graph boundary

For each contiguous layer-split device segment, capture one complete S-row transformer
segment including:

1. every full-indexer layer in the segment;
2. every shared-indexer layer in the segment;
3. fixed-capacity indexer score and top-k selection;
4. sparse attention/gather and latent contractions;
5. grouped S-row MoE;
6. cache writes for all speculative rows;
7. position/RoPE staging;
8. boundary output production.

Inter-device transfers may remain outside the graph initially. The primary target is to
remove the thousands of per-window kernel dispatches and the multiple graph ranges inside
each device segment.

### 4.3 Reuse the promoted S=1 recipe

The S-row graph must inherit all of the fixes that made the production S=1 segment graph
exact and stable:

- captured `torch.topk` under `_segment_graph_active`;
- a fixed-width, `-inf`-masked score bucket rather than `kc[:live_len]` graph shapes;
- fixed-capacity contiguous latent gather source;
- RoPE position-source staging;
- raw-BC capture together with the position-source fix;
- request-safe graph reset/invalidation from `e62d356`;
- per-layer staged `T/cs/active` state, not the flaky shared staging shortcut;
- exact live-length masking for each S row;
- graph-safe cache destinations and speculative rewind.

### 4.4 Primary code surfaces

Start with these current locations; line numbers will move:

- `exllamav3/model/model_ls.py`
  - `_forward_ls_graphed`
  - `_forward_ls_graph_core`
  - the old `_forward_ls_tv_graphed` machinery is reference only, not the new base
- `exllamav3/modules/mla.py`
  - `_segment_graph_*` state/buffer helpers
  - target-verify full-score indexer around `GLM_MTP_TV_INDEXER_FULL_SCORE`
  - captured Torch top-k selection
  - `forward_cache_latent_target_verify`
  - seqlen==1 gates for contiguous gather/BMM/graph paths that need safe S-row widening
- `exllamav3/modules/block_sparse_mlp.py`
  - grouped small-row dispatch and capture gate
- `exllamav3/generator/generator.py`
  - generic verify window construction
  - accept/rewind integration
- `GLM/bench_step3_decode_vs_ctx.py`
  - verifier window timing and A/B output
- `GLM/run_3bpw_64k_mtp_d2.sh`
  - base target/draft/placement environment; rename or generalize only after a win

### 4.5 Capture-window correctness

The prior graph taught an important lifecycle rule: a segment captured during a live target
window can feed provisional outputs into later segments before every graph exists. Pure
replay was exact while the capture-producing window was initially wrong.

Avoid using a real generation window as the first capture. Preferred design:

1. allocate all fixed S-row buffers;
2. capture every device segment against sacrificial static inputs/state;
3. rewind or discard all provisional cache and module side state;
4. start real verification only after all graphs exist;
5. never make the first request pay with a partially captured logical window.

If capture must occur lazily, the complete end-to-end window must be rerun after all segment
graphs exist, with all caches, indexer state, params/device caches, exports, and graph staging
reset to their pre-window state. The sacrificial pre-capture design is simpler and preferred.

---

## 5. Mandatory bit-exact harness before performance work

Recreate the useful part of the removed `probe_mtp_s3_graph_parity.py`, generalized to S=4.
Use one target prefill and compare from the identical cache/state snapshot:

1. eager S=4 reference;
2. eager repeat with poisoned rejected/tail rows;
3. graph capture/replay candidate;
4. pure graph reuse over changing accepted advances.

Require exact equality for:

- logits for all S rows;
- exported hidden states for all S rows;
- every transformer-layer output tap;
- ordered top-k from all 21 full-indexer layers;
- paged latent cache rows;
- indexer cache rows;
- b12x/cache side rows where used;
- logical cache lengths and rewind metadata;
- accepted-path advancement across a mixed schedule, e.g. `4,1,3,2,4,2,1,3`.

The gate is binary: max absolute difference must be zero for the selected exact tensors.
Do not substitute an acceptance-delta gate. Acceptance is too branch-sensitive to localize a
graph error.

**Hard rule:** no acceptance or speed benchmark is permitted until the S=4 pure replay arm
and capture lifecycle both pass exact parity.

---

## 6. Benchmark ladder and kill gates

All GPU runs are long-running model jobs: run them in named tmux sessions and tee logs to
`/home/remichu/logs/`. After every run, update `GLM/experiment_result.md` with both prefill
and decode, exact env/placement/cache/context, acceptance, and generation quality.

### Gate A — CPU/static checks

- `py_compile` changed Python files
- focused unit tests for S-row state/buffer staging
- `tests/test_glm_decode_segment_graph.py`
- `tests/test_speculative_rewind_cache.py`
- `git diff --check`

### Gate B — 4k forced-sparse exact parity

- 4,096-token natural prompt
- force sparse from 2,048
- FP16 target/draft cache sized only for the probe
- S=4
- all graph debug/tensor taps enabled
- exact harness only; throughput N/A

Kill or debug before proceeding if any tensor differs. Do not interpret generated acceptance.

### Gate C — 4k speed smoke

- same-process non-MTP, eager MTP D3, graphed MTP D3
- 4 warm + 128 measured tokens
- `EXL_BSM_F_THRESHOLD=5`
- coherent generation required

Continue only if the complete graph's derived window is faster than eager. A 4k loss after
one clean debug-off rerun is a real warning; profile graph replay/segment handoffs before
running 32k.

### Gate D — 32k fast-iterate decision

- production sparse threshold 32,768
- natural text first; one configuration only
- exact 8-GPU placement
- 4 warm + 256 measured tokens preferred for acceptance stability
- compare same-process non-MTP, eager D3, graph D3
- report prefill tok/s + TTFT, decode tok/s, T, p1/p2/p3, conditional acceptance, window ms,
  and generated quality

Go to 64k if:

- graph window ≤ 80 ms, preferably ≤ 75 ms;
- graph acceptance matches eager from an identical post-prefill state;
- coherent generation, `max_run=1`;
- no bounds or stale-row errors.

### Gate E — 64k production gate

- same target/draft and exact 64k placement
- same-session true promoted non-MTP control
- production contiguous-cache shape must fit in both arms
- 4 warm + at least 256 measured tokens for development; 512 for promotion
- natural and code workloads for the final decision
- three runs each only after a single-run win

Initial success:

- prefill ≥ 1,500 tok/s and TTFT reported;
- decode ≥ 35 tok/s;
- coherent 256+ token output;
- no repeated-token/newline degeneration;
- graph survives five fresh processes.

Promotion target:

- three-run median decode ≥ 38 tok/s, or at least +20% versus matched production control;
- prefill within 5% of the matched non-MTP production pipeline;
- acceptance and quality recorded for both workloads.

Permanent graph kill condition:

- complete whole-segment S=4 graph cannot reach bit-exactness with the full known-good S=1
  recipe; or
- bit-exact graph remains slower than eager at 32k after graph ranges are truly one per device
  segment and debug/profiling hooks are off.

If killed, retain eager MTP at 32k and stop graph work. Do not return to partial-device
allowlists or the old TV graph.

---

## 7. 64k prefill repair: target prefill first, draft seed second

The prior final 64k MTP gate reported only ~332 prefill tok/s because the MTP runner could
not use the production graph-off prefill pipeline. This must be fixed before promotion even
if decode wins.

Desired lifecycle:

1. run the target prompt through the unchanged production pipeline:
   `GLM_PREFILL_PIPELINE=1 GLM_PREFILL_PIPELINE_GRAPH=0`
   with per-segment completion sync;
2. export only the final target hidden state and sampled/bonus token needed to initialize the
   draft;
3. allocate/materialize the draft cache without changing target prompt state;
4. run one draft-extend/seed call;
5. begin generic speculative verification.

The draft model does not need to process the target prompt through a second full target
forward. This separation mirrors the conceptual SGLang flow and should remove the current
`GLM_MTP_PREFILL_PIPELINE` dependency on target prefill graph capture.

Correctness gate:

- target-only production prefill versus target-prefill-plus-draft-seed from the same prompt;
- compare bounded logits/top-k and coherent generated behavior under the accepted GLM prefill
  nondeterminism policy;
- exact cache/position/hidden checks only at narrow boundaries where exactness is meaningful;
- three natural/code prompt generations for the final pipeline A/B.

Do not let a decode-only win ship with a 4–5× TTFT regression.

---

## 8. Depth policy after S=4 works

Do not begin by copying SGLang's 4-step/6-row settings. Our kernels, topology, draft quant,
and acceptance distribution differ.

Order:

1. promote/validate D3/S=4;
2. add D2/S=3 bucket for weak-acceptance fallback;
3. test D4/S=5 only if the measured marginal accepted fourth token pays for the extra row;
4. graph the draft loop only after the target graph wins.

Choose depth using the observed marginal rule:

```text
add another draft position only when:

    p_next / delta_window_seconds > current_effective_tokens / current_window_seconds
```

Use a rolling estimate and hysteresis:

```text
D4 -> D3 -> D2 -> normal decode
```

The fallback must be able to make MTP never materially worse on low-acceptance text. Keep
separate natural/code statistics in the experiment log; do not choose depth from a single
generated branch.

---

## 9. Speed model and expected outcome

Measured inputs:

- promoted non-MTP 64k decode: 28.42–28.69 tok/s (~35 ms/token);
- current optimized eager D2 64k verifier: ~91.6 ms/window;
- current grouped D3 S=4 adds roughly 10–12 ms over D2 at 32k;
- matched draft acceptance is sufficient: D2 pooled T ~2.59–2.67 at 64k;
- 32k D3 measured T=2.540 natural and 2.953 code in the targeted threshold run.

Expected complete-graph windows:

| shape | conservative window | stretch window |
|---|---:|---:|
| D2 / S=3 | 65–68 ms | 58–62 ms |
| D3 / S=4 | 75–80 ms | 68–72 ms |

Projected 64k decode:

| acceptance regime | T | 80 ms | 72 ms | 68 ms |
|---|---:|---:|---:|---:|
| conservative natural | 2.4 | 30.0 | 33.3 | 35.3 |
| typical natural/mix | 2.7 | 33.8 | 37.5 | 39.7 |
| strong code | 3.0 | 37.5 | 41.7 | 44.1 |

Expected production band: **35–42 tok/s**, approximately **+22% to +46%** versus 28.69.

Stretch 45–50 tok/s requires some combination of:

- S=4 window near or below 65–68 ms;
- T ≥ 3.0 at 64k;
- a profitable D4 bucket;
- draft-loop graph saving another 1–3 ms;
- no production-contiguous memory compromise.

Near-2×/55–60 tok/s should not be promised on this topology. Achieving it likely requires
homogeneous pure TP/EP hardware or a materially faster verifier/MoE kernel, not just Python
graph plumbing.

---

## 10. Work explicitly out of scope until the graph gate

Do not spend time on:

- restoring or tuning the old `_forward_ls_tv_graphed` Route-2 graph;
- shared-layer-only graph ranges or device allowlist bisection;
- acceptance-gated graph debugging instead of exact tensor parity;
- more eager region-by-region MLA-tail ports (the last one measured zero gain);
- draft-head retraining;
- full BF16 draft placement—the 19.9 GB block does not fit cleanly with the current target
  placement and acceptance is already adequate;
- SGLang container benchmarking on this exact rig—the 460.8 GB model exceeds aggregate VRAM;
- pure uneven TP8 as a prerequisite; it already measured much slower or failed quality;
- dense-only MTP optimization;
- D1 as the main route;
- D4/D5 before D3 graph performance is proven;
- reporting decode-only results.

Keep existing useful work:

- matched MUL1/FP16-fusion overlay;
- cached speculative rewind callbacks;
- default-off full-score S-row indexer improvement;
- D3 grouped-GEMV threshold finding;
- derived verifier-window timing in the benchmark;
- the eager MTP Gallama profile for interactive 32k use.

---

## 11. Evidence and next-session reading order

Read in this order:

1. `GLM/README.md` — current production status and latest 32k MTP result.
2. This file.
3. `GLM/experiment_result.md`, entries starting around:
   - 2026-07-12 00:42 — final original 64k NO-GO;
   - 2026-07-12 01:02 — retained S-row full-score indexer port;
   - 2026-07-12 15:49–16:30 — exact-but-slower partial Route-1 graph;
   - 2026-07-12 16:43–16:56 — D1/D2/D3 depth sweep and threshold-5 D3 win.
4. `GLM/RECOMMENDATION_MTP_D2_SPEED_WIN_2026-07-11.md`, especially §9 for the arithmetic
   and the earlier full-segment idea; supersede its implementation details with this plan.
5. `GLM/ADVICE_MTP_WINDOW_BLOCKER_2026-07-12.md` for the host/dispatch diagnosis; supersede
   its statement that Route 1 was untried with the later partial-Route-1 results documented
   here.
6. `GLM/PROFILE_DECODE_64K_3BPW_2026-07-11.md` for the promoted S=1 graph recipe and 64k bar.
7. `GLM/run_3bpw_64k_mtp_d2.sh` and `GLM/run_mtp_depth_sweep_32k.sh` for reproducible runner
   settings.

Historical conclusion correction for future agents:

> “Route 1 failed” means the exact shared-layer-only fragmented graph failed speed. It does
> not mean a complete S-row device-segment graph including full indexers was implemented and
> falsified.

---

## 12. First actions in the new session

1. Confirm no model/quant/placement paths changed and inspect the dirty tree without touching
   unrelated work.
2. Write the S=4 exact-parity harness first, with no runtime graph implementation yet.
3. Add focused CPU tests for S=4 staged `T/cs/active`, row destinations, fixed score/top-k
   buffers, and cache writes crossing a page boundary.
4. Generalize the promoted `_forward_ls_graph_core` around an explicit `S` bucket; do not
   branch from `_forward_ls_tv_graph_core`.
5. Capture one complete contiguous segment per device, including full indexers.
6. Run the 4k exact gate in tmux and log it.
7. Only after exactness: one 4k speed smoke, then the single 32k fast-iterate gate.
8. If 32k wins, repair/separate 64k target prefill and run the 64k promotion ladder.
9. Update `GLM/experiment_result.md` after every check/run and commit each validated increment.

Success is not “graph capture works.” Success is:

```text
64k sparse prefill >= 1,500 tok/s
64k coherent decode >= 35 tok/s initially, >= 38 tok/s for promotion
exact verifier graph parity at the selected internal boundaries
same-session win over the true production control
```
