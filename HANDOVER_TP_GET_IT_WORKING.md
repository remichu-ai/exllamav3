# Handover — Get full MiniMax-M3 ExLlamaV3 TP working (and faster than layer-split)

Date: 2026-06-22
Created from: TP GatedMLP split debug session

This is the starting handover for a new session. Goal is practical: **make tensor-parallel correct AND faster than the current 6-GPU layer-split baseline** for the full MiniMax-M3 3bpw EXL3 model.

---

## START HERE (2026-06-22, NEW NEW LATEST) — 2x RTX PRO 6000 default TP is now the main path

The machine now has two NVIDIA RTX PRO 6000 Blackwell Workstation Edition cards. Use them first:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Default TP2 expert-parallel MoE is now correct and fast enough to beat the old layer-split baseline after the 2026-06-22 NCCL broadcast and local-bsz1-routing changes:

```text
model: /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090
mode: TP2 default expert-parallel MoE, dense, NCCL, no placement YAML, no moe_tensor_split
use_per_device: 88,88
prompt_tokens=2050, prefill_tokens=2049, decode_tokens=64
prefill=2022.88 tok/s
decode=54.51 tok/s
correctness: exact 64-token match vs runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens
```

The first key code optimization was in `exllamav3/model/model_tp_backend.py`: `TPBackendNCCL.broadcast()` now uses NCCL `dist.broadcast()` for CUDA tensors instead of the native shared-memory fallback. `EXL_TP_BCAST_NATIVE=1` restores the old fallback for diagnostics. The second was in `exllamav3/modules/block_sparse_mlp.py`: import the routing gate on all TP ranks and compute routing locally for bsz1 decode, while keeping output-rank routing + broadcast for prefill.

Fair 2x RTX PRO 6000 layer-split baseline on the same prompt/fixture is also exact but slower at runtime: load 29.1s, prefill 632.75 tok/s, decode 49.15 tok/s. TP2 is ~3.2x faster in prefill and ~11% faster in decode, with slower load (~60.8s).

Do **not** start with the older 6-GPU EP × TP / device-5-straggler path unless specifically testing mixed-GPU placement. With 2x RTX PRO 6000, use **TP2 + `hybrid` sparse prefill/dense decode** as the main practical runtime direction for long-context serving. Dense remains useful as a 2k exact fixture/debug baseline, but MiniMax-M3 is designed for sparse attention and long-context tests showed `hybrid` prefill is faster at 8k/16k/64k. The next optimization target is code-side default TP decode: reduce/overlap per-layer routing broadcast cost, reduce synchronization points/token if mathematically safe, and optimize `BlockSparseMLP` bsz1 GEMM/shared-expert overhead.

Validation command:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 64 \
  --warmups 0 --repeats 1 --use-per-device 88,88 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --fail-on-token-mismatch
```

---


## START HERE (2026-06-22, SUPERSEDED BY 2x RTX PRO 6000 DEFAULT TP RESULT) — implement MoE EP × TP

This section supersedes the older `START HERE` immediately below. The previous manual-placement task was completed and produced an important diagnostic result, but it did **not** produce a serving-speed win.

### Completed in the latest session

1. Manual TP placement YAML override was implemented and committed:
   - commit: `7d0c94a Add manual TP placement YAML override`
   - new option: `--placement-yaml`
   - env fallback: `EXL_TP_PLACEMENT_YAML`
   - files touched: `exllamav3/model/model_tp_alloc.py`, `exllamav3/model/model_tp.py`, `bench_minimax_m3_sparse_attention.py`, `debug_tp_expert_parallel_forward.py`

2. Added placement files:
   - `placement_dev5_idle.yaml`
   - `placement_dev5_idle_balanced.yaml`

3. Full 3.0bpw validation result for the exact-match manual placement:

   ```text
   placement_dev5_idle.yaml routed experts: cuda:0=63 cuda:1=20 cuda:2=15 cuda:3=15 cuda:4=15 cuda:5=0
   model: /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090
   CUDA_VISIBLE_DEVICES=4,0,2,1,3,5
   mode: TP6, dense, expert-parallel MoE, NCCL, tp_dev_limits=""
   prompt_tokens=2050, prefill_tokens=2049, decode_tokens=64
   load=57.2s
   prefill=990.4 tok/s
   decode=36.9 tok/s
   correctness: exact 64-token match vs runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens
   ```

4. Phase profiling confirmed the intended device-5 effect:
   - device 5 has no routed-expert `gemm` bucket when assigned 0 routed experts
   - the old ~1000 us/call device-5 GEMM straggler is gone
   - per-rank BSM totals are balanced around ~21.6-24.3 ms/tok
   - remaining decode cost is now broadcast/shared-expert/allreduce synchronization, not the device-5 routed GEMM

5. A less RTX-6000-heavy placement was tested and failed correctness:

   ```text
   placement_dev5_idle_balanced.yaml routed experts: cuda:0=48 cuda:1=24 cuda:2=19 cuda:3=19 cuda:4=18 cuda:5=0
   prefill=962.3 tok/s
   decode=36.1 tok/s
   correctness: mismatch at token 33, expected 200020 got 10
   ```

### Updated conclusion

Manual placement works and is a useful diagnostic/long-term asset, but the exact-match device-5-idle placement is **not faster than layer-split**:

| Mode | Prefill | Decode | Correctness | Notes |
|---|---:|---:|---|---|
| Layer-split dense | ~1003-1119 | **46.49** | exact | current serving baseline |
| TP6 default expert-parallel | **~1238** | ~12 | mostly/exact for default short checks | fastest prefill, terrible decode due device 5 GEMM wait |
| TP5 default, drop device 5 | **~1259** | 37.9 | token-0 drift | straggler gone, still below layer-split decode |
| TP6 manual, device 5 has 0 routed experts | 990.4 | 36.9 | exact 64-token | straggler gone, still below target |
| TP4 `--moe-tensor-split` | ~736-856 | 48-50 | fails 64-token | fast decode, bad prefill/correctness |

Therefore the next implementation direction is **MoE EP × TP**: expert-parallel groups with tensor-parallel pairs inside each expert group, e.g. `EP3 × TP2` over 6 GPUs.

### New implementation target

Read and follow:

```text
EP_TP_MOE_IMPLEMENTATION_PLAN.md
```

High-level target:

```text
6 GPUs = 3 expert-parallel groups × 2-way tensor parallel inside each group
```

Example desired ownership:

```text
cuda:0 + cuda:1 own experts 0..43, split channels 0..1536 / 1536..3072
cuda:2 + cuda:3 own experts 43..86, split channels 0..1536 / 1536..3072
cuda:4 + cuda:5 own experts 86..128, split channels 0..1536 / 1536..3072
```

Current ExLlamaV3 `BlockSparseMLP.tp_import()` supports either:

```text
unit == "experts"   -> expert subset, full channels
unit == "channels"  -> all experts, channel subset
```

The needed new mode is both at once:

```text
unit == "experts_channels" -> expert subset AND channel subset
```

Suggested plan representation:

```python
plan[device][key] = (expert_first, expert_last, channel_first, channel_last, "experts_channels")
```

Start simple: keep the existing global MoE all-reduce for v0. Do **not** start by implementing NCCL subgroups. Global all-reduce should sum partial outputs from both expert groups and TP channel splits, and is easier to validate.

### Why this is worth trying

EP × TP may sit between the two current extremes:

- default expert-parallel: fast prefill, slow decode
- full `--moe-tensor-split`: fast decode, slow prefill/load and correctness drift

Expected if it works:

```text
decode: hopefully >36.9 tok/s and maybe close to 45-50 tok/s
prefill: hopefully better than full --moe-tensor-split (~740-850 tok/s), maybe closer to default TP
correctness: uncertain; must validate against the 64-token fixture
```

### GPU 5 / display note

The slow device is physical `nvidia-smi` index 5, PCI `00000000:F1:00.0`, RTX 3090. A query on 2026-06-22 showed:

```text
nvidia-smi index 0: RTX 5090, PCI 00000000:01:00.0, display_active=Enabled
nvidia-smi index 5: RTX 3090, PCI 00000000:F1:00.0, display_active=Disabled
```

So the problematic GPU 5 is **not** the display-active GPU according to `nvidia-smi --query-gpu=index,name,pci.bus_id,display_active,display_mode`.

Hardware diagnosis of GPU 5 remains separate in `DEVICE5_STRAGGLER_DIAG.md`.

### Validation after EP × TP implementation

Use the same strict full-model fixture:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 64 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" \
  --placement-yaml placement_ep3_tp2.yaml \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --fail-on-token-mismatch
```

Record every run in `experiment_result.md` and commit completed changes.

---


## START HERE (2026-06-22, LATEST) — build YAML manual placement, then no-expert-on-device-5

This section supersedes the older `## START HERE` and `### UPDATE` blocks below for next-session direction. Keep the older blocks as history; do not re-derive what they already explain.

### Resolved: the TP decode bottleneck is NOT NCCL, NOT router skew — it is one GPU

Default TP expert-parallel MoE is **correct** (`Tokens: [758, 18935, ...] MATCH`) and has the **fastest prefill** (~1238 tok/s, +10% over layer-split). Its only problem was decode at ~12 tok/s. That is now fully decomposed via env-gated per-rank phase profiling (`EXL_TP_PROFILE=0`, `EXL_BSM_PHASE_PROFILE=1`, `--profile-bsm-phases`):

- The historical `~1061 us/call` "MoE all-reduce" bucket was **peer-wait, not NCCL**.
- **One rank — device 5 (RTX 3090, PCI `F1`, nvidia-smi idx 5) — spends ~1000 us/call in the routed-expert `exl3_mgemm` GEMM**, ~10x the other two identical 3090s (~83-148 us/call). Every other rank then blocks in `all_reduce` waiting for it.
- Dropping device 5 (TP5 on `4,0,2,1,3`) removes the straggler entirely; all 5 ranks balance at ~22-24 ms/tok and decode reaches **37.9 tok/s**. The straggler does **not** move to another GPU.
- `util/diag_gpu_health.py` shows device 5 is **healthy on generic compute + PCIe** in both isolated and 6-way concurrent. So the straggler is specific to the EXL3 `exl3_mgemm` expert kernel on that card (could be card, riser, or kernel-specific). Full hardware diagnosis is split out to **`DEVICE5_STRAGGLER_DIAG.md`** for a separate session; do NOT chase it here.

### Current best configs (measured this date)

| Mode | Prefill | Decode | Correctness | Load |
|---|---:|---:|---|---:|
| Layer-split (6 GPU, non-TP) | ~1003-1119 | **46.49** | exact (64-tok fixture) | ~29s |
| TP6 default expert-parallel | **1238** | ~12 | `[758...]` correct | 58s |
| TP5 default (drop device 5) | **1259** | 37.9 | token-0 flip `[2985...]` (bf16 drift) | 58s |
| TP4 + `--moe-tensor-split` | ~736-780 | 48-50 | fails token 21/33 | ~187s |

No single mode wins both prefill and decode yet. Layer-split wins decode; TP5/TP6 win prefill. **The prize is TP6 default but with device 5 idle for MoE** -> keeps correct TP6 reduction + ~1238 prefill + (predicted) ~45 decode.

### NEXT WORK (the actual task for the new session)

#### Task A — Build a YAML-driven manual TP placement loader (long-term asset)

Goal: load the model with an explicit, per-device-per-module placement read from a YAML file, bypassing the automatic memory-ratio planner. This is the reusable tool that lets us say exactly what goes where. Build this FIRST; it unblocks the experiment below and is useful long-term.

**Why this and not a one-off patch:** we want to control placement from config without editing code each time, and to interleave cleanly with ExLlama's existing TP import so normal loading is untouched.

**How TP loading currently works (the interleave point):**
- `exllamav3/model/model_tp_alloc.py`: `TPAllocator.initial_split()` computes per-device channel counts via `ratio_split(channels, memory_ratios)`; `compile_tp_plan()` turns them into `plan[dev][key] = (first, last, unit)` (unit = "experts" or "channels"). Keys: `moe` (BlockSparseMLP routed experts), `attn` (Attention heads/channels), `mlp`/`gated_mlp` (GatedMLP channels), plus the shared-expert allocation.
- Each module's `tp_import(local_context, exported, plan)` then reads `plan[key]` and imports its slice. **`tp_import` already consumes the plan unchanged**, so the minimal interleave is to override the PLAN, not to rewrite each module's `tp_import`.

**Design (v1 = global per-key override; matches current plan shape):**

```yaml
# placement.yaml -- v1: one slice list per module key, device = CUDA ordinal in the active group
# Ranges are [first, last). Use first==last for an idle device. Omit a key (or set `auto`) to use the automatic ratio_split.
moe:
  - {device: 0, first: 0,   last: 26}
  - {device: 1, first: 26,  last: 52}
  - {device: 2, first: 52,  last: 77}
  - {device: 3, first: 77,  last: 103}
  - {device: 4, first: 103, last: 128}
  - {device: 5, first: 0,   last: 0}   # idle: 0 routed experts
attn: auto
# gated_mlp/shared expert: auto (or override the same way)
# future v2: per-layer override under a `layers:` section; v1 is global per key
```

**Interception point (recommended):** in the TP loader/planner path (around `model_tp_alloc.compile_tp_plan`, or in `model_tp.py` right after the auto plan is built), if a placement YAML is provided, replace `plan[dev][key]` for every key present in the YAML and leave the rest as auto. Then the existing dispatch + `tp_import` run unchanged. Add `--placement-yaml <path>` to `bench_minimax_m3_sparse_attention.py` and `debug_tp_expert_parallel_forward.py` (and/or env `EXL_TP_PLACEMENT_YAML`).

**Validation the loader must do:**
- For each overridden key, slices must be contiguous and cover `[0, N)` with no gaps/overlaps; an explicit idle device (`first == last`) is allowed and contributes zero. Print the final plan and per-device expert/channel counts.
- After load, verify each device's VRAM fits its caps (manual placement means the user owns memory feasibility; the loader should still fail loudly on OOM, which happens naturally).

**Correctness guarantee to rely on (verified this session):** `BlockSparseMLP.forward` returns `torch.zeros_like(x)` when `num_local_experts == 0` (the "Empty slice" branch, `block_sparse_mlp.py` ~line 817). So an idle device contributes an exact zero to the MoE all_reduce -> the MoE sum is unchanged. Device 5 still joins the NCCL `all_reduce` (NCCL is collective; all ranks must call it). Use the **NCCL** backend for this experiment; its `all_reduce` ignores the `contribution` flag and just sums, which is what we want.

#### Task B — Use the loader to test no-expert-on-device-5 (the best-of-both attempt)

Once Task A lands, create a `placement.yaml` that assigns 0 routed experts to device 5 and spreads the 128 over the other 5 (e.g. the layout above). Keep `attn`, shared expert, and GatedMLP on `auto` (or also move them off device 5 if profiling shows residual cost). Predicted: device 5 does no slow `exl3_mgemm` -> no straggler -> decode approaches the TP5 number (~38 tok/s) or better, while keeping the correct 6-way NCCL reduction (no TP5 token-0 drift, since the reduction group is unchanged).

Reproducer after Task A:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 64 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" \
  --placement-yaml placement_dev5_idle.yaml \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --fail-on-token-mismatch
```

Also run with `--profile-bsm-phases` (via the debug script) to confirm device 5's `gemm` bucket drops to ~0 and no rank is a straggler.

### Success criteria for Task B

1. Correctness: exact match on the 64-token golden fixture (ideal). If low-margin token flips appear (the `10` vs `200020` / `758` vs `2985` class seen in all other TP modes), document them; they are the known bf16 all-reduce drift, not a placement bug. The bar to beat is TP6-default (which matches `[758...]`).
2. Decode >= 40 tok/s (toward layer-split 46.5).
3. Prefill >= 1100 tok/s (TP6 default already ~1238).
4. Phase profile: device 5 `gemm avg_us` near 0 and `total per_tok_ms` balanced across all 6 ranks (no straggler).

### Guardrails (carry forward from older sections)

- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is **required** for reliable autosplit/load (AGENTS.md).
- Do not trust speed-only runs: always record generated tokens + correctness in `experiment_result.md` (repo policy).
- Full-model validation required: a backend can match the mini4 fixture while changing full-model output. Use the full 3.0bpw quant at `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090` and the 64-token fixture.
- Do not chase NCCL latency or router rebalancing first; the bottleneck is proven to be device 5's mgemm, addressed by Task B.

### Companion files

- `DEVICE5_STRAGGLER_DIAG.md` — hardware diagnosis of device 5 (separate session).
- `util/diag_gpu_health.py` — generic GPU compute/PCIe concurrency triage.
- `experiment_result.md` — full log; the 2026-06-22 "decomposed" and "TP5" entries have the per-rank phase tables.
- Older handover sections below retain superseded hypotheses + history.

---


## START HERE — current handover state as of 2026-06-22

Older sections below contain now-superseded hypotheses. **Use the `## START HERE (2026-06-22, LATEST)` section at the very TOP of this file as the actionable handover;** the rest of this file is history and detail.

### UPDATE 2026-06-22 — user priority changed: speed-first, focus default TP expert-parallel MoE decode

User direction for the next session: **prioritize finding the fastest decode+prefill configuration together.** Correctness issues in ExLlama internals can be escalated to the ExLlama creator if needed; for this repo session, focus first on the speed bottleneck that could give both fast prefill and fast decode.

Current practical conclusion:

```text
Default TP expert-parallel MoE: prefill ~1238 tok/s, decode ~12 tok/s
TP4 --moe-tensor-split / attn=1: prefill ~780 tok/s, decode ~48 tok/s but not fully correct
Layer-split baseline: prefill ~1003-1119 tok/s, decode ~46.5 tok/s
```

Therefore the highest-upside target is now:

```text
Make default TP expert-parallel MoE decode fast, because it is the only known TP family with prefill already faster than layer-split.
```

This likely needs code work inside `exllamav3/modules/block_sparse_mlp.py` / `BlockSparseMLP` expert-parallel bsz1 decode. It is **not just NCCL tuning**: previous profiling showed raw NCCL and attention all-reduces are already tens of microseconds, while the MiniMax expert-parallel MoE decode bucket was ~1061 us/call. That bucket likely includes pending expert work / stream synchronization / imbalance before the collective.

Speed-first task list for the next session:

1. Reproduce/profile default TP expert-parallel MoE decode on full 3bpw with `EXL_TP_PROFILE=1` and `--profile-modules`.
2. Instrument inside `BlockSparseMLP.forward()` / `BlockSparseMLP.mlp()` for bsz1 expert-parallel mode to separate routing, expert GEMMs, shared experts, stream sync, and all-reduce wait.
3. Optimize that path so default TP keeps its ~1238 tok/s prefill while decode approaches tensor-split/layer-split speed.
4. Only after speed direction is clear, re-run 64-token correctness. If correctness remains an ExLlama numerical/kernel issue, prepare a minimal report for upstream.

Do **not** spend the next session primarily on more broad correctness chasing unless it blocks measuring/optimizing the speed path.

### UPDATE 2026-06-22 — 64-token fixture invalidates short-prefix TP claims

A trusted 64-token layer-split dense golden decode has now been saved at:

```text
runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens
```

`bench_minimax_m3_sparse_attention.py` now has `--compare-tokens`, `--fail-on-token-mismatch`, `--teacher-force-compare-tokens`, and `--decode-topk` for exact long-fixture comparisons and top-k debugging.

Important result: the previous TP4 tensor-split "best" only matches the first 21 tokens of the 64-token fixture. It is **not correct** under the stricter full-model greedy check:

```text
layer-split dense golden: load 29.9s, prefill 1003.1 tok/s, decode 46.49 tok/s
TP4 + NCCL + --moe-tensor-split: load 189.6s, prefill 736.8 tok/s, decode 48.25 tok/s, mismatch at token 21 (expected 10, got 35)
TP6 default NCCL/native: decode ~12.8 tok/s, mismatch at token 29 (expected 200020, got 10)
```

Teacher-forced top-k confirms the mismatch persists under the exact golden prefix, so this is not only autoregressive drift after a prior bad token. The mismatching choices are low-margin newline/control-token choices, but exact token correctness still fails. Do **not** call any TP mode valid based only on the old first-16-token prefix.

### Primary target for next session

**Focus first on targeted logits / hidden-state diff, not more speed testing.** The immediate target is to explain why TP changes the argmax under the exact same teacher-forced prefix:

```text
TP4 + NCCL + --moe-tensor-split: first mismatch at decode pos 21, expected 10, got 35
TP6 default: first mismatch at decode pos 29, expected 200020, got 10
```

The next session should build or use a targeted debug path that captures layer/block-level hidden-state deltas and final logits/top-k at the first mismatch position. Attribute the drift to one of:

```text
attention output / residual
MoE BlockSparseMLP output / residual
dense GatedMLP output / residual
norm / residual glue / cache position handling
```

Only after the mismatch source is understood should speed optimization continue. The final practical target remains:

```text
Full MiniMax-M3 3.0bpw TP decode must match the 64-token fixture and beat the non-TP/layer-split baseline.
```

Current layer-split baseline to beat after correctness:

```text
trusted 64-token fixture run: decode 46.49 tok/s, prefill 1003.1 tok/s
older 16-token baseline: decode ~43.6 tok/s, prefill ~1119.6 tok/s
```
### Current best known config

For the full MiniMax-M3 3.0bpw EXL3 quant:

```text
/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090
```

Current best measured runtime mode is:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 16 \
  --warmups 1 --repeats 1 --use-per-device 88,28,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" --moe-tensor-split
```

Result: **TP4 + NCCL + `--moe-tensor-split` on `CUDA_VISIBLE_DEVICES=4,0,2,1`** is fastest measured so far on short-prefix checks, but it is not accepted as correct under the 64-token fixture:

```text
load 189.6s, prefill 736.8 tok/s, decode 48.25 tok/s, mismatch at token 21 vs 64-token golden
```

This slightly beats the layer-split decode run (`46.49 tok/s`) but fails correctness. The next target is no longer just "make TP faster"; it is "make TP match the 64-token fixture, then make it faster than layer-split."

### Key observations so far

1. **The expensive TP collectives are not from the MiniMax-M3 sparse indexer.** Current dense-debug runs used `minimax_m3_dense_attn=True`, and `minimax_m3_indexer.py` does not call `all_reduce`. The measured all-reduces come from TP output reductions in attention and MoE/MLP modules.

2. **TP tensor-split decode currently does 120 all-reduces/token:**

   ```text
   60 layers * 2 reductions/layer = 120 all-reduces/token
   60 x tag="attn"
   57 x tag="moe"
   3 x tag="gated_mlp"
   ```

   Sources:
   - `exllamav3/modules/attn.py`: `params["backend"].all_reduce(x, tag="attn")`
   - `exllamav3/modules/block_sparse_mlp.py`: `all_reduce(..., tag="moe")`
   - `exllamav3/modules/mlp.py`: `all_reduce(..., tag="gated_mlp")`

3. **Fusing attention + MoE into one reduction is not valid for MiniMax-M3's current block.** MiniMax-M3 uses serial `TransformerBlock`:

   ```text
   x -> attn_norm -> attn -> reduce -> x += attn
     -> mlp_norm(x after attn) -> mlp/moe -> reduce -> x += mlp
   ```

   The MLP input depends on the reduced attention result, so we cannot compute `attn_partial + mlp_partial` and reduce once without changing math. The existing one-reduce trick in `ParallelDecoderBlock` only applies to architectures where attention and MLP are parallel from the same normalized input, not MiniMax-M3.

4. **Raw NCCL is not the first bottleneck.** Serial microbench shows `(1,1,6144)` all-reduce is tens of microseconds, not ~1 ms:
   - TP2 `4,0`: `~16-19 us`
   - TP4 `4,0,2,1`: `~36-51 us`
   - TP5 `4,0,2,1,3`: `~36-40 us`
   - TP6 `4,0,2,1,3,5`: `~35-38 us`

5. **Default expert-parallel TP decode is slow because of MiniMax `BlockSparseMLP` expert-parallel bsz1 decode.** Per-tag profiling showed attention all-reduces normal (`~52 us/call`) but MoE bucket huge (`~1061 us/call`). That bucket likely includes pending expert work / stream synchronization, not NCCL alone.

6. **`--moe-tensor-split` fixes the old MoE decode bottleneck by splitting every expert across GPUs.** MoE all-reduce bucket drops to `~41-53 us/call`, and decode reaches `48-50 tok/s`.

7. **TP4 is currently better than TP6 for this machine.** TP4 has lower all-reduce time (`~4.95 ms/tok` vs TP6 `~6.71 ms/tok`) and similar non-collective time (`~15.5 ms/tok`). TP4 also loads faster (`187s` vs TP6 `306s`).

8. **TP5 is invalid right now.** It is fast but mismatches after token 9. Likely because MiniMax tensor-split MoE uses `intermediate_size // 128 = 24` channel units, and 24 does not split cleanly over 5 GPUs. Avoid TP5 until correctness is fixed.

9. **TP3 tensor-split does not currently fit the full quant** with tested limits (`4,0,2`, `88,28,21`): OOM during load.

10. **Per-rank module profiler is implemented.** `debug_tp_expert_parallel_forward.py --profile-modules` enables `EXL_TP_MODULE_PROFILE=1`, resets after prefill, and prints per-rank/module CUDA timing summaries from all TP workers. A TP4 tensor-split run on `CUDA_VISIBLE_DEVICES=4,0,2,1` with `--use-per-device 88,28,21,21` matched the known 16-token prefix and showed very balanced profiled module-forward time across ranks (`~34.4-34.5 ms/tok` under profiler overhead). The RTX PRO 6000 output rank was **not** an obvious slow-rank bottleneck in that run. Attention and BlockSparseMLP were comparable, with attention slightly higher.

11. **RTX 6000 cap reduction to `60,28,21,21` failed to load.** It OOMed on visible GPU 1 / RTX 5090 while importing split `BlockSparseMLP` weights. Lower RTX 6000 caps from the original B/C/D list are unlikely to fit unless the other device caps or device group also change.

### Current bottleneck after TP4 tensor-split

TP4 64-token profile:

```text
wall:            20.79 ms/tok
all_reduce:       4.95 ms/tok
non_collective:  15.53 ms/tok
```

After tensor-split, **non-collective compute is the main bottleneck**, not raw collective latency. However the design still has 120 small synchronization points/token, so reducing synchronization count would be valuable if a mathematically valid approach is found.

### Handover tasks for next session

#### Task 1 — Targeted logits / hidden-state diff at first mismatch

Start here. Do not run more broad TP speed sweeps until the drift is attributed.

Recommended first target: **TP4 + NCCL + `--moe-tensor-split`**, because it is the only TP candidate close to layer-split decode speed and its first mismatch is early enough to debug quickly.

Use the exact same prompt and compare token file:

```text
runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens
```

Useful reproducer:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 24 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" --moe-tensor-split \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --teacher-force-compare-tokens --decode-topk 5
```

Known mismatch details for TP4 tensor-split:

```text
position 21 under golden prefix
layer-split top-5: [(10, 15.4609375), (35, 15.1953125), (2765, 14.140625), (1579, 12.6953125), (60, 12.5859375)]
TP4 top-5:        [(35, 14.046875), (10, 12.8828125), (2765, 12.3515625), (91, 11.3359375), (49, 10.359375)]
```

Suggested debug implementation:

1. Add an opt-in debug flag/env var so normal inference stays untouched.
2. In teacher-forced decode, run through decode pos 21 and capture per-layer tensors in both layer-split and TP4.
3. Compare after each major substep when possible:
   - input hidden state to layer
   - post-attention output before/after residual
   - post-MoE or post-GatedMLP output before/after residual
   - final norm/logits
4. Print compact stats, not whole tensors: max abs, mean abs, relative norm, cosine similarity, and top changed hidden dims.
5. Find the first layer/submodule where delta jumps materially, then inspect only that module.

If adding hooks is easier on a small model first, use the mini4 sandwich reference described below, but do not assume a mini-only pass proves full-model correctness.

#### Task 2 — Mini4 sandwich fallback if full-model debugging is too slow or noisy

If the full model is too slow to instrument, use the golden MiniMax-M3 mini4 sandwich fixture as a controlled attribution target:

```text
HF/source weights: /mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich
EXL3 weights:     /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich
Golden fixture:   tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json
```

Preferred mini correctness workflow is in the `minimax-m3-hf-testing` skill. Use the saved fixture input IDs, not regenerated prompts. Sequence lengths in the fixture include:

```text
1024, 1025, 2048, 2049, 4096, 4097, 8192, 8193, 16384, 16385
```

Mini-model purpose for this task:

- verify the hidden-state/logits-diff tooling is sane
- check whether TP/layer-split deltas appear in the same module category
- isolate block-boundary or cache-position bugs cheaply

Mini-model warning:

- the full model can still diverge even if mini4 matches
- the older first-4-layer mini fixture is not the golden source
- any speed/correctness claim for full TP still requires the full 3.0bpw model and the 64-token full fixture

#### Task 3 — Only after attribution: fix correctness, then optimize decode

Once the offending layer/module category is known, try the smallest fix that restores exact 64-token fixture match. Candidate areas based on current evidence:

- tensor-split quantized matmul/partition accumulation differences
- `BlockSparseMLP` tensor-split routing or down-projection accumulation
- attention head partition/reduction arithmetic
- cache position / residual dtype differences during teacher-forced decode

Validation after any fix:

```bash
# TP4 tensor-split must match all 64 tokens
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 64 \
  --warmups 0 --repeats 1 --use-per-device 88,28,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --tp-dev-limits "" --moe-tensor-split \
  --compare-tokens runs/full3bpw_layersplit_dense_2048_64tok_golden_2048_dense.tokens \
  --fail-on-token-mismatch
```

Do not report TP as successful unless exact generated tokens and speed are both recorded in `experiment_result.md`.

#### Task 4 — Deprioritized until correctness is explained

The following older ideas are still potentially useful, but should wait until after the hidden-state/logits diff identifies the correctness source:

- alternate TP4 device groups
- gentler planner/cap changes
- hybrid placement to reduce all-reduce count
- per-rank module speed profiling
- raw NCCL tuning

Do not use TP5 tensor-split for correctness-sensitive tests. Do not trust first-16-token matches.
### Do not spend time on these unless needed

- Do not chase raw NCCL first; it is already fast in serial microbench.
- Do not assume the MiniMax sparse indexer is causing the collective count; current all-reduces come from TP attention/MoE/MLP reductions.
- Do not try to fuse attention+MLP/MoE reductions in serial MiniMax-M3 `TransformerBlock` unless you redesign the math; the naive fusion is incorrect.
- Do not use TP5 tensor-split for correctness-sensitive tests.
- Do not use TP4 default expert-parallel result; it mismatched from token 0 in the latest run.
- Do not trust speed-only runs without generated token correctness.

## ✅ RESOLVED 2026-06-21 (this session) — read this before §2–§5

**§3 contradiction is fully explained; there was never a real contradiction.** `bench_minimax_m3_sparse_attention.py` line 13 sets `DEFAULT_TP_DEV_LIMITS = "attn=4,moe=6,mlp=4,linear=4"`. The old "default TP" bench command used `--tensor-p` *without* passing `--tp-dev-limits`, so it silently ran with `mlp=4` — the known-bad GatedMLP trigger. The debug script's default is `None`. Re-confirmed by re-run:

| Config (re-run this session) | Correct? | Prefill | Decode | Load |
|---|---:|---:|---:|---:|
| truly-default TP (`--tp-dev-limits ""`), NCCL, dense | **yes** `[758...]` exact | 1238.0 | 12.4 | 58.3s |
| old command (default `mlp=4` limits) | **no** `[2985...]` | 1231.7 | 12.4 | 56.4s |

So **default TP is correct and prefills FASTER than layer-split** (`1238` vs `1119.6 tok/s`, +10.7%). Decode is `12.4` in BOTH configs → the old `12.2 tok/s` was NOT caused by `mlp=4`; it is the inherent default-TP decode cost.

**§3 contradiction is fully explained; there was never a real contradiction.** `bench_minimax_m3_sparse_attention.py` line 13 sets `DEFAULT_TP_DEV_LIMITS = "attn=4,moe=6,mlp=4,linear=4"`. The old "default TP" bench command used `--tensor-p` *without* passing `--tp-dev-limits`, so it silently ran with `mlp=4` — the known-bad GatedMLP trigger. Re-confirmed by re-run:

| Config (re-run this session) | Correct? | Prefill | Decode | Load |
|---|---:|---:|---:|---:|
| truly-default TP (`--tp-dev-limits ""`), NCCL, dense | **yes** `[758...]` exact | 1238.0 | 12.4 | 58.3s |
| old command (default `mlp=4` limits) | **no** `[2985...]` | 1231.7 | 12.4 | 56.4s |

So **default TP is correct and prefills FASTER than layer-split** (`1238` vs `1119.6 tok/s`, +10.7%). Decode is `12.4` in BOTH configs → the old `12.2 tok/s` was NOT caused by `mlp=4`.

**Decode bottleneck IS diagnosed, but it is NOT fundamental — that earlier claim was WRONG and is superseded.** Env-gated profiling (`EXL_TP_PROFILE=1`, added this session) measured: 120 synchronous all_reduces/token = ~`62 ms/tok` (each ~`539 us`). Breakdown: 60 attn + 57 MoE + 3 dense-MLP all_reduces, exactly 2 per layer. Non-collective floor ~`16.7 ms/tok`.

The non-fundamental proof: **Nex-N2 (397B MoE, 60 layers, same node, same NCCL/native backend) also does exactly 120 all_reduces/token but at `69 us/call` (`8.3 ms/tok`) — and decodes at `42-48 tok/s`, FASTER than its layer-split.** So the node CAN do fast collectives. MiniMax's `539 us/call` is **7.6x slower than Nex-N2's `69 us/call`** for the same 6-way float32 all_reduce, and that 7.6x is the ENTIRE decode gap (compute floors are nearly identical: ~16.7 vs ~15 ms/tok). **This is MiniMax-specific and potentially fixable.** See the Nex-N2 comparison entry in `experiment_result.md` and the "Next-session focus" section below.

## ✅ UPDATE 2026-06-22 — per-collective mystery narrowed to MiniMax expert-parallel MoE

The raw NCCL hypothesis is refuted. A new raw `torch.distributed.all_reduce` microbench on the same 6-GPU group measured fp32 6144-element all-reduce at only `~35-36 us/call`; f32→bf16→f32 round-trip is also only `~31-40 us/call`. There is no 4096→6144 threshold cliff.

Enhanced `EXL_TP_PROFILE=1` per-tag profiling shows MiniMax default TP is slow specifically in **expert-parallel BlockSparseMLP decode**, not attention or raw NCCL:

| Config | Correct? | Decode wall | Attn AR | MoE AR bucket |
|---|---:|---:|---:|---:|
| MiniMax default TP, expert-parallel MoE | yes `[758...]` | `81.17 ms/tok` (`~12.3 tok/s`) | `52 us/call` | **`1061 us/call`** |
| MiniMax `--moe-tensor-split` | yes `[758...]` | `23.97 ms/tok` profile / `48.0 tok/s` bench | `56 us/call` | **`53 us/call`** |
| Nex-N2 TP | n/a | `40.3 tok/s` | `42 us/call` | `101 us/call` |

So the earlier `539 us/call` average was a misleading aggregate: attention is normal, but 57 MiniMax MoE layers dominate. The MoE "all_reduce" timing bucket likely includes pending expert-parallel MoE work or stream synchronization before the collective, not just NCCL latency.

Current tradeoff is now clear: default expert-parallel TP has fast prefill (`~1238 tok/s`) but slow decode; `--moe-tensor-split` has correct and faster-than-layer-split decode (`48.0 tok/s` vs `43.6`) but slow prefill (`851.6 tok/s`) and very slow load (`306s`). Next focus should be optimizing MiniMax expert-parallel `BlockSparseMLP` bsz1 decode, or exploring a way to use expert-parallel/default TP for prefill and tensor-split MoE for decode without reloading.


## ✅ UPDATE 2026-06-22 — TP4 tensor-split looks best so far; TP5 incorrect

Follow-up group-size profiling found that smaller TP groups help a little, but raw NCCL was still not the main bottleneck. Serial raw all-reduce latencies for `(1,1,6144)` are roughly: TP2 `~16-19 us`, TP4 `~36-51 us`, TP5 `~36-40 us`, TP6 `~35-38 us`. An earlier overlapping microbench run showed bogus `~ms` latencies due benchmark interference; ignore overlapping runs.

Full MiniMax full-3bpw dense decode results:

| Config | Correctness | Decode | Notes |
|---|---:|---:|---|
| TP6 `--moe-tensor-split` | first 16-token golden prefix OK | 64-token profile `22.29 ms/tok`; previous bench `48.0 tok/s` | all-reduce `6.71 ms/tok`, non-collective `15.37 ms/tok` |
| TP4 `--moe-tensor-split` on `4,0,2,1` | first 16-token golden prefix OK | 64-token profile `20.79 ms/tok`; bench `50.0 tok/s` | all-reduce `4.95 ms/tok`, non-collective `15.53 ms/tok`, load `187s` |
| TP5 `--moe-tensor-split` on `4,0,2,1,3` | **mismatch after token 9** | bench `49.7 tok/s` but invalid | likely non-even MiniMax MoE 24 channel-units / 5-way split issue |
| TP3 `--moe-tensor-split` on `4,0,2` | not loaded | OOM | full quant does not fit current limits |
| TP4 default expert-parallel MoE | **mismatch from token 0** | invalid | do not use |

Current recommendation for further testing: **TP4 + NCCL + `--moe-tensor-split` on `CUDA_VISIBLE_DEVICES=4,0,2,1`**. It is the fastest valid full-model config measured so far and uses one fewer 3090. Remaining bottleneck is mostly non-collective compute (`~15.5 ms/tok`) rather than all-reduce (`~5 ms/tok`), so next profiling should add per-module/inside-module compute timings across ranks.
## SUPERSEDED older lead — retained for history

The old "per-collective latency mystery" framing below was useful but is now superseded by the START HERE section. Raw NCCL is not the main bottleneck; the current best lead is per-rank/per-module non-collective profiling for TP4 `--moe-tensor-split`, especially checking whether RTX 6000's large memory allocation makes it the slowest rank.
### MLP correctness quirk (mlp=3/4/5, section 4) — low priority, leave it

Zero speed payoff. Working workaround exists (avoid mlp=3/4/5; default path correct). Almost certainly numerical drift (same top candidates reorder). Document + accept; do not spend time here.

### Quick reference — state of success criteria

| Criterion | Baseline | TP (default) | Status |
|---|---:|---:|---|
| 1. Correctness (greedy) | [758...] | [758...] exact | Done |
| 2. Prefill >= 1119 tok/s | 1119.6 | 1238 (+10.8%) | Done |
| 3. Decode >= 43.6 tok/s | 43.6 | 12.7 | Open — see lead above |
| 4. Load ~28s | 27.6 | 58.3 | Lower priority |

### Tooling available next session

- `EXL_TP_PROFILE=1` + `profile_reset()`/`profile_summary()` on `TPBackendNCCL` (zero overhead when off; reports counts, gpu ms, bytes, first dtype+shape)
- `EXL_TP_AR_NATIVE_F32=1` — skip the f32->bf16 conversion in all_reduce (diagnostic; no effect measured)
- `debug_tp_expert_parallel_forward.py --profile-tp` — MiniMax decode profile + per-token wall + submodule tally
- `bench_tp_generic_decode.py` — generic TP/layer-split decode bench for any EXL3 model (e.g. Nex-N2), with `--profile-tp`

All runs: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Full detail + commands in `experiment_result.md` 2026-06-21 entries: "TP SS3 reconciliation...", "TP decode bottleneck profiled...", and "TP backends + Nex-N2 comparison...".

---

Companion files:
- `TP_GATEDMLP_SPLIT_ISSUE_REPORT.md` — detailed write-up of the GatedMLP partial-split drift issue
- `HANDOVER_TP_MLP_SPLIT_DEBUG.md` — earlier handover (some conclusions now superseded, see below)
- `HANDOVER_TP_DEBUG_2.md` — earlier handover for the gather bug (already fixed)
- `experiment_result.md` — full log of every run; new session should keep appending here

---

## 1. The goal / success criteria

TP is "working" when ALL of these hold on the full model:

1. Greedy decode matches the trusted 6-GPU layer-split baseline token-for-token (current expected first token `758`, full seq in `debug_tp_expert_parallel_forward.py`).
2. Prefill is at least as fast as layer-split (`~1119 tok/s` at 2k).
3. Decode is at least as fast as layer-split (`~43.6 tok/s` at 2k).
4. Load time is not absurdly worse than layer-split (`~28s`).

Current non-TP baseline to beat (6-GPU layer-split, dense, 2k prompt, 16 decode):

```
prefill 1119.6 tok/s   decode 43.6 tok/s   load 27.6s   CORRECT
```

---

## 2. State of TP right now (read this first)

There are multiple TP configurations and they are NOT all broken. Do not assume "TP is broken."

| Config | Correct? | Prefill | Decode | Load | Notes |
|---|---:|---:|---:|---:|---|
| layer-split dense (non-TP) | yes | 1119.6 | 43.6 | 27.6s | baseline to beat |
| TP default, no dev limits, NCCL | **yes (latest)** | 1264.8 (old bench) | 12.2 (old bench) | 55.2s | see §3 reconciliation needed |
| TP dense `--moe-tensor-split` | yes | 844.7 | 45.9 | 328.5s | correct but slower prefill + slow load |
| TP hybrid `--moe-tensor-split` | **no** | 830.7 | 44.6 | 327.5s | wrong tokens |
| TP with `tp_dev_limits mlp=3/4/5` | **no** | — | — | — | GatedMLP partial-split drift |

Most important takeaways:
- **The default TP path (no flags) appears CORRECT in the latest reproduction** — this is good news and is the fast-prefill path. The old bench labelled it wrong; see §3.
- The `mlp=3/4/5` partial-split issue is a **secondary, narrow** problem with a workaround.
- `--moe-tensor-split` makes things correct but slow (especially load), so it is not the path we want.

---

## 3. RECONCILE THIS FIRST — default TP correctness inconsistency

There is a contradiction the new session must resolve before anything else.

Earlier bench (`experiment_result.md`, "6-GPU TP dense, expert-parallel MoE"):
```
--tensor-p --tp-backend nccl --tp-output-device 0   (no --moe-tensor-split, no tp_dev_limits)
=> WRONG from token 0  (produced 2985..., baseline 758...)
=> prefill 1264.8 tok/s, decode 12.2 tok/s
```

Latest reproduction THIS session (`debug_tp_expert_parallel_forward.py`, same default TP):
```
no flags => Mode: TP, tp_dev_limits=default, NCCL
=> MATCH, token [758]   (both cached and --no-cache-forward)
```

These disagree. Possible reasons to check:
- Code state changed between runs (the OutputGather `dst_offset` fix and any other commits). Re-run the OLD bench command and confirm.
- Prompt / cache settings differ between the bench script and the debug script.
- The bench "wrong" result may have been contaminated by a stale saved-token comparison.

Action:
1. Re-run the exact old bench command (`runs/full3bpw_tp6_nccl_dense_2048_16tok`).
2. Re-run the debug script default TP with `--decode-tokens 16` and confirm all 16 tokens match the known-good sequence.
3. If default TP is now fully correct, the main remaining TP problem is just **decode speed** (old bench showed 12.2 tok/s vs 43.6), not correctness.

---

## 4. Open issue A — GatedMLP partial-split drift (`mlp=3/4/5`)

This only triggers when `tp_dev_limits` constrains dense MLP to a subset of GPUs. It is a narrow case, NOT the default TP path.

Trigger:
- `tp_dev_limits mlp=3`, `mlp=4`, `mlp=5` → greedy token flips
- `mlp=1`, `mlp=2`, `mlp=6`, no limit → fine
- `attn=` or `moe=` limits alone → fine

What we ruled out:
- Not MoE expert-parallel (MoE shows `num_local=128/128`, all local, no split).
- Not NCCL-specific (native backend also fails).
- Not `BC_GatedMLP.run_bsz1()` (disabling it, same wrong output).
- Not KV-cache only (fails in full no-cache forward too).

What we observed:
- First hidden-state divergence is after layer 0, but it is SMALL (looks like fp drift).
- The bad prompt has extremely low top-logit margin, so tiny drift flips greedy:
  - no-cache default: `[(758, 32.875), (2985, 32.6875), (194648, 32.34375)]`
  - no-cache mlp=4:   `[(194648, 32.6875), (758, 32.625), (2985, 32.625)]`
- Same top candidates, just reordered.
- Layer 0/1 mlp=4 split: `0:6784, 6784:8960, 8960:10624, 10624:12288` (two GPUs get 0 channels). All 128-aligned.

Open question: is this expected non-bit-exactness from a different reduction partition, or a real bug? Has not been proven either way.

Safe workaround already known: avoid `mlp=3/4/5`; use `mlp=1`, `mlp=2`, `mlp=6`, or no limit.

Full detail: `TP_GATEDMLP_SPLIT_ISSUE_REPORT.md`.

---

## 5. Open issue B — TP hybrid with `--moe-tensor-split` is wrong

```
TP hybrid + --moe-tensor-split => wrong tokens, matched the old incorrect expert-parallel sequence
prefill 830.7 tok/s, decode 44.6 tok/s
```

Likely the MiniMax-M3 sparse/indexer path does not round-trip correctly through TP even with tensor-split MoE. Since `--moe-tensor-split` is the slow path anyway, this is lower priority than §3, but worth knowing.

---

## 6. Environment & exact reproduction

Python:
```
/home/remichu/miniconda3/envs/exl_minimax/bin/python
```

Model:
```
/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090
```

Required env (also required by repo AGENTS.md):
```
CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=4,0,2,1,3,5
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Visible devices in order: RTX PRO 6000 Blackwell, RTX 5090, RTX 4090, 3x RTX 3090.
`use_per_device=88,28,21,21,21,21` GB.

Known-good token sequence (layer-split baseline, this prompt):
```
[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]
```

### Reproduce the good default TP path
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py
# expect [758, ...] MATCH
```

### Reproduce the GatedMLP drift
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --tp-dev-limits "mlp=4"
# expect MISMATCH from token 0
```

### Reproduce the old "wrong expert-parallel" bench (to reconcile §3)
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens 2048 --modes dense --decode-tokens 16 \
  --warmups 1 --repeats 1 --use-per-device 88,28,21,21,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 \
  --save-tokens runs/full3bpw_tp6_nccl_dense_2048_16tok_rerun
```

---

## 7. Debug tooling already added this session

`debug_tp_expert_parallel_forward.py` now has:
```
--tp-backend nccl|native          compare backends
--disable-gated-mlp-bc            skip BC_GatedMLP.run_bsz1() bsz1 path
--no-cache-forward                full-context flash_attn_nc, one next-token argmax
--print-dense-mlp-splits          print TP plan ranges for dense GatedMLP layers
--trace-module-norms              print output stats after each module on output device
--print-topk N                    print top-k logits for the checked token
```

`exllamav3/model/model_tp_fn.py` got a gated `debug_tp_trace` hook (prints per-module stats on the output device only). `exllamav3/modules/mlp.py` got a gated `disable_gated_mlp_bc` forward param. Both are debug-only and off by default.

Existing TP debug scripts to reuse/extend:
- `util/tp_gather_debug.py` (gather monkey-patch, from HANDOVER_TP_DEBUG_2)
- `util/tp_layer_debug.py` (designed for mini model, adapt for full TP)
- `util/compare_minimax_m3_layer_outputs.py` (HF vs EXL3 layer-output pattern)
- `util/compare_minimax_m3_intralayer.py` (intralayer compare)

---

## 8. Key code locations

TP plumbing:
- `exllamav3/model/model_tp.py` — loader, dispatch, forward_tp/prefill_tp, plan
- `exllamav3/model/model_tp_fn.py` — `mp_model_forward`, `mp_model_forward_lm_head_argmax`, dispatch loop, debug trace hook
- `exllamav3/model/model_tp_backend.py` — `TPBackendNCCL.all_reduce` (note: casts fp32→bf16 for reduce), `TPBackendNative.all_reduce` (CPU-assisted via `pg_all_reduce_cpu`)
- `exllamav3/model/model_tp_alloc.py` — `TPAllocator`, `top_k_mask_`, `compile_tp_plan`, plan = list[dict], device-indexed

Module TP:
- `exllamav3/modules/mlp.py` — `GatedMLP.tp_import()` (channel split path), `make_tp_allocation`, forward all-reduce
- `exllamav3/modules/block_sparse_mlp.py` — `BlockSparseMLP.tp_import()` (MoE path, limit_key="moe")
- `exllamav3/modules/attn.py` — attention TP (limit_key="attn")
- `exllamav3/modules/quant/exl3.py` — `LinearEXL3.tp_import_split()` (how gate/up/down channel slices are imported)
- `exllamav3/modules/gather.py` — `OutputGather` (site of the previously fixed `dst_offset` self-copy bug)

---

## 9. Already-fixed TP bug (for context, do not re-fix)

OutputGather self-copy offset bug (HANDOVER_TP_DEBUG_2): gather concatenation produced wrong logits because of a missing `dst_offset` on the output device's self-copy path. Fixed. After the fix, 2-GPU native and NCCL first-token dense checks match HF/reference top-1. This was the root cause of the original 2-GPU TP failure.

---

## 10. Recommended order of work for the new session

1. **Reconcile §3 first.** Re-run the old bench and the debug-script default TP with full 16-token decode. Decide: is default TP now fully correct? If yes, the TP-correctness story is mostly solved and the real remaining work is decode speed.

2. **If default TP decode is slow (12.2 vs 43.6):** profile where time goes in `forward_tp`. Suspects: per-layer NCCL all-reduce latency (6 ranks, every attn/mlp), the synchronous pseudo-worker ordering, or `end_cpu_reduce_jobs`. This is the highest-value item if default TP is correct.

3. **Then look at the GatedMLP drift (§4) only if you still want partial `mlp` splits.** Otherwise it is a non-blocker because the workaround (no `mlp` limit) is the default path anyway. If you do dig in:
   - compare full hidden-state deltas (max/mean/RMS) per layer, not just summary stats
   - test a high-margin prompt to see if it still flips (distinguishes fp drift from real bug)
   - reconstruct one GatedMLP layer unsplit vs split-and-summed
   - check reduce precision (`TPBackendNCCL.all_reduce` bf16 cast)

4. **TP hybrid correctness (§5)** is lowest priority; revisit only if you specifically need sparse attention under TP.

5. Keep appending every run to `experiment_result.md` (repo policy) and commit after validation.

---

## 11. Quick "is TP worth it right now?" answer (for context)

As of this session: **no, do not use TP for production yet.** The only correct TP configs measured are either slower than layer-split (`--moe-tensor-split`) or have an unresolved decode-speed problem (default TP old bench). Use 6-GPU layer-split for serving. This handover is for the session that tries to change that.
