# HANDOVER — GLM-5.2 Expert-Parallel / Expert-Spill Exploration

Date: 2026-07-08
Repo/worktree: `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`
Branch at handover: active GLM branch; check `git status` before editing.

## User goal

Find the **best speed path for this specific machine**, not just the simplest answer. The user wants a path that:

- maximizes speed on the mixed rig: RTX PRO 6000 Blackwell x2, RTX 5090, RTX 4090, RTX 3090 x4
- keeps a simple fallback to existing LS runtime
- is creative and uses the extra 3090s if they can help
- does not promote slow multi-TP placements just because they fit

## Current conclusion from multi-TP placement work

The mixed multi-TP placement was made to run, but it is slow:

- Model: `/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1`
- Topology: `GLM/glm5_2_placement_3bpw_tp2pp_blackwell_3090tp.yaml`
- 16k result: `375.7` prefill tok/s, `17.79` decode tok/s, coherent generation
- Current all-LS 3.0bpw MUL1 baseline: about `1032.2` prefill tok/s, `22.59` decode tok/s

Why mixed multi-TP is slow:

1. LS→TP boundary sends a full hidden state to every TP rank.
   - For chunk 2048: `1 x 2048 x 6144 fp32` ≈ 50 MiB.
   - Tail TP on 4x3090 effectively fans this to all 4 ranks.
2. The 64 MiB TP SHM arena overflowed; this was fixed by CPU-only overflow fallback, but that means D2H/H2D for large hidden-state handoffs.
3. Prefill pipeline is LS-only, so the mixed TP+LS topology ran serialized.
4. 3090s owning whole tail layers puts slow cards directly on the critical path.

Important committed fix from prior session:

- Commit: `b8d151e Fix segmented TP CUDA IPC fallback`
- Files touched:
  - `exllamav3/model/model_tp.py`
  - `exllamav3/model/model_tp_shared.py`
  - `GLM/experiment_result.md`
  - `GLM/HANDOVER_3BPW_MULTITP_PLACEMENT_2026-07-08.md`
- Main fix: CPU-only overflow fallback in `SMProducer.send()` so CUDA tensors are not pickled into multiprocessing payloads.

## New creative direction: router-skew-aware expert spill / expert-parallel sidecars

Do **not** start with full layer TP or full expert TP. The promising idea is:

```text
Fast LS owner GPU per layer:
  attention
  router/gate
  shared expert
  hot routed experts
  combine/residual

3090 sidecar group:
  cold routed experts only
```

This keeps the existing LS pipeline as the skeleton. The 3090s are not whole-layer owners. They are remote expert workers for selected routed experts.

Fallback should be simple:

```bash
GLM_EXPERT_SPILL=0  # exact existing LS path
GLM_EXPERT_SPILL=1  # experimental hot-local / cold-remote expert path
```

## Definitions

- **Hot expert**: an MoE expert selected frequently by the router in a specific layer.
- **Cold expert**: an expert selected rarely by the router in a specific layer.
- Hot/cold is **per layer**, not global.
- We do not know the hot experts upfront except for always-used shared experts. We must measure router outputs.

Example desired skew:

```text
Layer 60:
  top 25-40% experts handle 80-90% of routed expert calls
  remaining cold experts handle 10-20%
```

If this skew exists, cold experts can be spilled to 3090s with limited communication. If routing is flat/uniform, abort expert spill.

## Why this may be better than mixed TP

Mixed TP tail communicates the full hidden state for every token to every rank:

```text
full hidden chunk -> 4x3090 TP ranks
```

Expert spill communicates only selected token rows routed to remote experts:

```text
only rows for cold remote experts -> 3090 sidecars
```

This can win only if remote/cold traffic is small enough and can be overlapped with local expert compute.

## Big risk / honest caveat

Expert spill can be **more communication** than LS if routing is uniform or if too many experts are remote. This is why the first step must be profiling. Do not implement sidecar kernels before proving skew.

Success gate before implementation:

```text
For enough important layers, local hot experts cover >=80% routed expert calls.
Prefer >=90% for a strong go signal.
If coverage is flat/uniform, do not build expert spill.
```

## Profiling step — do this first

Add a lightweight expert-router usage profiler to GLM MoE forward.

Needed counters:

- per layer
- per expert id
- prefill vs decode if practical
- routed call count after top-k routing
- optionally token count and weighted route probability sum

Run on real prompts at:

- 16k first, because this is the fast-iterate target
- optionally 32k if 16k skew looks promising

Output desired:

```text
layer_id, total_routed_calls, expert_count
coverage_top_8, coverage_top_16, coverage_top_32, coverage_top_64
per_expert_counts sorted descending
```

For GLM, top-k routing is top-8 per token, so total routed calls per MoE layer during prefill is roughly:

```text
seq_len * 8
```

unless special handling changes this.

Suggested env/API:

```bash
GLM_MOE_PROFILE=1
GLM_MOE_PROFILE_PATH=GLM/logs/glm_moe_profile_16k_20260708.json
```

Keep profiler overhead acceptable; this is not a speed benchmark. Correctness/generation still matters.

## Where to instrument

Likely locations to inspect:

- `exllamav3/modules/block_sparse_mlp.py`
- GLM architecture wiring in `exllamav3/architecture/glm5_moe_dsa.py`
- Any fused MoE route/index tensors used before `ext.exl3_moe` or routed GEMV/GEMM paths

Need identify where selected expert ids are available for GLM MoE in prefill/decode. Count expert ids there, before dispatching experts.

Keep changes gated behind env. No overhead when disabled.

## Profile interpretation

After one 16k run, compute for each layer:

```text
coverage(k) = sum(counts of top k experts) / sum(counts of all experts)
```

Potential decisions:

### Strong go

```text
top 25-40% experts cover >=85-90% for most layers
```

Build hot-local/cold-remote expert spill prototype.

### Weak/mixed go

```text
some layers skewed, some flat
```

Prototype only on the skewed layers. Keep flat layers fully local/LS.

### No go

```text
top 50% experts cover only ~50-60%
```

Routing is too uniform. Expert spill likely loses. Stop.

## Implementation idea if profiling passes

Start with **Mode A: whole-expert sidecar sharding**, not TP-inside-expert first.

```text
fast owner GPU:
  hot experts + shared expert

3090-0:
  selected cold experts
3090-1:
  selected cold experts
3090-2:
  selected cold experts
3090-3:
  selected cold experts
```

Why Mode A first:

- simpler than TP inside expert group
- less intra-3090 communication
- easier fallback
- tests the core bet: remote routed rows are small enough

Only consider **Mode B: TP inside 3090 expert group** if Mode A shows one 3090 is overloaded or a remote expert is too large/slow.

## Communication model to keep in mind

For a remote expert sidecar:

1. Owner GPU computes router.
2. Split routed token rows:
   - local experts run on owner GPU
   - remote experts get compact row batches sent to sidecar GPU(s)
3. Owner runs local experts while sidecars run remote experts.
4. Sidecar outputs return to owner GPU.
5. Owner combines weighted expert outputs and continues residual path.

Need overlap. If implementation is synchronous serial remote-call then it may lose even with good skew.

## Suggested first prototype if skew is good

Gated envs:

```bash
GLM_EXPERT_SPILL=1
GLM_EXPERT_SPILL_MAP=GLM/glm5_2_expert_spill_map_16k.json
GLM_EXPERT_SPILL_CPU_BOUNCE_PAIRS=...
```

Spill map generated from profiler, per layer:

```json
{
  "layers": {
    "60": {
      "owner": 0,
      "local_experts": [0, 3, 8, 12],
      "remote": {
        "4": [64, 65, 66],
        "5": [67, 68, 69],
        "6": [70, 71, 72],
        "7": [73, 74, 75]
      }
    }
  }
}
```

Do not hardcode expert ids in code.

## Benchmark / correctness requirement

For every experiment, update `GLM/experiment_result.md`.

Use fast-iterate first:

- 16k
- prefill + decode, never decode-only
- coherent generation required
- record exact env, placement, reserve, chunk size, cache size

Compare against current relevant baselines:

- 3.0bpw MUL1 all-LS 16k: about `1032.2` prefill / `22.59` decode
- mixed multi-TP 16k negative reference: `375.7` prefill / `17.79` decode
- 2.25bpw production sparse 16k: see `AGENTS.md` for current target

## Important constraints

- Keep GLM work in `GLM/` docs/logs.
- Do not mix with MiniMax root experiment log.
- Long runs in tmux with logs.
- Commit completed code/docs after validation.
- No JS/TS semicolons irrelevant here.

## Immediate next action for new session

1. Inspect GLM MoE routing implementation and locate selected expert IDs.
2. Add env-gated per-layer/per-expert router profiler.
3. Run one 16k profiling run on 3.0bpw MUL1 all-LS baseline, not multi-TP.
4. Write coverage table to `GLM/experiment_result.md`.
5. Decide whether expert spill is worth prototyping.

## 2026-07-08 profiling result — expert spill is a no-go on the 16k MUL1 run

Implemented an env-gated profiler in `exllamav3/modules/block_sparse_mlp.py` and ran the 3.0bpw MUL1 all-LS 16k baseline with coherent generation. Profile JSON:

```text
GLM/logs/glm_moe_profile_16k_mul1_exact_20260708.json
```

Result: routing is too flat for cold-expert sidecars. Across 74 MoE layers, prefill coverage averages were top-8 `0.22`, top-16 `0.36`, top-32 `0.54`, top-64 `0.75`. Tail layers `60-76` were similarly flat: top-32 `0.47-0.56`, top-64 `0.70-0.79`. Only layer `3` reached strong skew (`top32=0.84`, `top64=0.96`).

Conclusion: do not prototype whole-expert spill yet. It would move too many routed token rows to the 3090 sidecars and likely lose to communication/coordination overhead. If revisiting, profile natural prompts and/or 32k first, but the 16k fast-iterate evidence is a no-go.
Do **not** start by implementing remote expert execution. Profile first.
