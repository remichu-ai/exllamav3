# Implementation Plan — MiniMax-M3 MoE EP × TP in ExLlamaV3

Date: 2026-06-22

Goal: add an experimental **2D MoE placement** for `BlockSparseMLP`, e.g. `EP3 × TP2` on 6 GPUs, so each rank owns an expert subset **and** a channel slice inside those experts.

This is intended to explore layouts similar to vLLM-style `expert_parallel_size=3` + `tensor_parallel_size=2`:

```text
6 GPUs = 3 expert-parallel groups × 2-way tensor parallel inside each expert group
```

Current ExLlamaV3 modes are only one-dimensional for MoE:

- default expert-parallel: each device owns full-channel experts for an expert range
- `--moe-tensor-split`: every selected TP device owns all experts, but only a channel slice of each expert

The missing mode is:

```text
rank/device owns: expert range [E0, E1) AND intermediate channel range [C0, C1)
```

---

## Important context from current investigation

### `BlockSparseMLP` origin

`BlockSparseMLP` is an existing generic ExLlamaV3 MoE module, not a MiniMax-only module created in this repo. It is used by multiple architectures, including:

- Qwen3 / Qwen3.5 MoE
- Mixtral
- Gemma MoE
- MiniMax-M2/M3
- others

This repo/session added MiniMax-M3 support/debugging/profiling around it, but the core module is ExLlamaV3 MoE infrastructure.

### Why EP × TP is worth testing

Observed full MiniMax-M3 3bpw behavior at ~2k prompt / 64 decode:

| Mode | Prefill | Decode | Correctness |
|---|---:|---:|---|
| Layer-split dense | ~1003-1119 tok/s | 46.49 tok/s | exact |
| TP6 default expert-parallel | ~1238 tok/s | ~12 tok/s | exact short/default fixture |
| TP5 default, dropping device 5 | ~1259 tok/s | 37.9 tok/s | token-0 drift |
| TP6 manual placement, device 5 has 0 routed experts | 990.4 tok/s | 36.9 tok/s | exact 64-token fixture |
| TP4 `--moe-tensor-split` | ~736-856 tok/s | 48-50 tok/s | fails 64-token fixture |

Manual placement proved that device 5's routed-expert GEMM straggler can be removed, but decode still does not beat layer-split. Full tensor-split gives fast decode but hurts prefill/load and has correctness drift.

EP × TP may provide a middle ground:

- less extreme than full all-rank MoE tensor-split
- more parallel routed expert GEMM than default expert-parallel
- more placement freedom for the bad/slow GPU

This is not guaranteed to win. Correctness is the biggest risk because MiniMax-M3 has low-margin token flips under different reduction/partition orders.

---

## Current code locations

TP planner / loading:

- `exllamav3/model/model_tp_alloc.py`
  - `TPAllocation`
  - `TPAllocator.initial_split()`
  - `TPAllocator.compile_tp_plan()`
  - current manual YAML override helpers
- `exllamav3/model/model_tp.py`
  - builds allocator
  - applies placement YAML
  - dispatches `plan` to workers
- `exllamav3/model/model_tp_fn.py`
  - worker plan/local context dispatch

MoE module:

- `exllamav3/modules/block_sparse_mlp.py`
  - `BlockSparseMLP.make_tp_allocation()`
  - `BlockSparseMLP.tp_export()`
  - `BlockSparseMLP.tp_import()`
  - `BlockSparseMLP.forward()`

Current `BlockSparseMLP.tp_import()` modes:

```python
first, last, unit = plan[key]

if unit == "channels":
    # tensor-split all experts by intermediate channels
    num_local_experts = exported["kwargs"]["num_experts"]
    gu_split = (True, first, last)
    d_split = (False, first, last)
    exported["kwargs"]["intermediate_size"] = last - first
    gates = [_import_i_split("gates", i, gu_split) for i in range(num_local_experts)]
    ups = [_import_i_split("ups", i, gu_split) for i in range(num_local_experts)]
    downs = [_import_i_split("downs", i, d_split) for i in range(num_local_experts)]
    routing_first = 0
    routing_last = num_local_experts

elif unit == "experts":
    # expert-parallel full-channel expert subset
    num_local_experts = last - first
    gates = [_import_i("gates", i) for i in range(first, last)]
    ups = [_import_i("ups", i) for i in range(first, last)]
    downs = [_import_i("downs", i) for i in range(first, last)]
    routing_first = first
    routing_last = last
```

EP × TP should combine these two branches.

---

## Proposed plan representation

Use a new MoE-only plan unit, for example:

```python
plan[device][key] = (expert_first, expert_last, channel_first, channel_last, "experts_channels")
```

Alternative names are okay, but keep it explicit. Do not overload the existing 3-tuple because many modules assume `(first, last, unit)`.

Only `BlockSparseMLP.tp_import()` should consume this new 5-tuple/unit at first.

---

## Proposed YAML schema v0

Add support for a new selector such as `moe_2d` or `moe_ep_tp`.

Example EP3 × TP2 over 6 ranks:

```yaml
# EP3 x TP2 example. Device ids are CUDA ordinals in CUDA_VISIBLE_DEVICES order.
moe_ep_tp:
  - {device: 0, expert_first: 0,  expert_last: 43,  channel_first: 0,    channel_last: 1536}
  - {device: 1, expert_first: 0,  expert_last: 43,  channel_first: 1536, channel_last: 3072}

  - {device: 2, expert_first: 43, expert_last: 86,  channel_first: 0,    channel_last: 1536}
  - {device: 3, expert_first: 43, expert_last: 86,  channel_first: 1536, channel_last: 3072}

  - {device: 4, expert_first: 86, expert_last: 128, channel_first: 0,    channel_last: 1536}
  - {device: 5, expert_first: 86, expert_last: 128, channel_first: 1536, channel_last: 3072}
attn: auto
mlp: auto
```

For MiniMax-M3 full model, routed expert intermediate size appears as `intermediate_size = 3072` because tensor-split mode uses `intermediate_size // 128 = 24` channel units. Therefore TP2 channel slices should usually be aligned to 128:

```text
0..1536 and 1536..3072
```

Do not hard-code this globally; validate per `BlockSparseMLP` allocation.

### Device-5-aware variants

If GPU 5 is still slow after hardware testing, try not to place a heavy routed GEMM half on it. Possible variants:

1. EP3 × TP2 with device 5 paired with RTX PRO 6000 or RTX 5090, not another 3090.
2. Uneven expert group sizes, e.g. pair containing device 5 gets fewer experts.
3. Device 5 remains outside routed MoE but participates in attention/shared experts only, if memory/collectives make sense.

The YAML should allow uneven expert ranges as long as expert coverage is complete and channel coverage is valid within each expert group.

---

## Validation rules for EP × TP YAML

For each `BlockSparseMLP` allocation matched by `moe_ep_tp`:

1. Every active plan device must have exactly one entry.
2. Each entry validates:
   - `0 <= expert_first <= expert_last <= num_experts`
   - `0 <= channel_first <= channel_last <= intermediate_size`
   - channel boundaries aligned to the module's split requirement, likely 128
3. Expert coverage:
   - If grouping entries by identical `(expert_first, expert_last)`, the union of non-empty expert ranges must cover `[0, num_experts)` with no gaps/overlaps.
4. Channel coverage within each expert group:
   - For every expert range group, the channel slices across devices in that group must cover `[0, intermediate_size)` with no gaps/overlaps.
5. Idle devices:
   - Should be allowed only if explicitly intended.
   - An idle device could be represented as `expert_first == expert_last` or `channel_first == channel_last`.
   - For v0, avoid idle devices in `moe_ep_tp` unless the forward path is confirmed to return exact zeros for the 2D branch.

---

## Core implementation in `BlockSparseMLP.tp_import()`

Add a third branch:

```python
elif unit == "experts_channels":
    expert_first, expert_last, channel_first, channel_last = ...
    num_local_experts = expert_last - expert_first

    gu_split = (True, channel_first, channel_last)
    d_split = (False, channel_first, channel_last)

    exported["kwargs"]["intermediate_size"] = channel_last - channel_first

    gates = [_import_i_split("gates", i, gu_split) for i in range(expert_first, expert_last)]
    ups = [_import_i_split("ups", i, gu_split) for i in range(expert_first, expert_last)]
    downs = [_import_i_split("downs", i, d_split) for i in range(expert_first, expert_last)]

    routing_first = expert_first
    routing_last = expert_last
```

Why this should be mathematically reasonable:

- Gate/up projection for each local expert is split along intermediate output channels.
- Down projection for each local expert is split along intermediate input channels.
- Each device produces a partial hidden-state contribution for its expert subset and channel slice.
- Existing MoE `all_reduce` can sum all partial contributions globally.
- Devices that do not own the selected expert produce zero for that expert via the existing expert-parallel routing mask/sentinel logic.

Important: keep global all-reduce for v0. Do **not** start with custom NCCL subgroups. Global reduction is simpler and should be correctness-equivalent if partials are computed correctly.

---

## Potential forward-path gotchas

Check these carefully:

1. `self.intermediate_size`
   - In channel-split mode this is changed to local channel width.
   - EP × TP should do the same.

2. `self.num_local_experts`
   - Should be `expert_last - expert_first`.

3. Routing shift/sentinel:
   - In expert-parallel branch, selected global experts are shifted by `routing_first` and invalid experts are mapped to sentinel `E`.
   - EP × TP should reuse this behavior.

4. Fused/BC path compatibility:
   - `load_local()` constructs `BC_BlockSparseMLP` and buffers based on local experts and local intermediate size.
   - It may already work, but this is the highest-risk area.
   - If it fails, add an opt-in fallback for EP × TP to use the non-BC/non-fused path first for correctness, then optimize.

5. Shared experts:
   - `shared_experts` is currently imported through its own `GatedMLP` TP allocation.
   - For v0, leave shared expert allocation unchanged/auto.
   - Do not mix shared-expert placement with routed MoE EP × TP until routed experts are validated.

6. Reduction dtype/order:
   - MiniMax-M3 is numerically fragile. Different partitioning can flip low-margin tokens.
   - Exact 64-token fixture match is the success bar, not just similar text.

---

## Suggested implementation steps

### Step 1 — Add parser/validator only

- Extend manual placement YAML loader in `model_tp_alloc.py` to recognize `moe_ep_tp`.
- Convert `moe_ep_tp` entries into 5-tuple plan entries for MoE `TPAllocation`s.
- Print summary like:

```text
moe_ep_tp: 57 allocation(s), sample=..., experts/channels:
  cuda:0 experts=0..43 channels=0..1536
  cuda:1 experts=0..43 channels=1536..3072
  ...
```

Verification:

- py_compile
- fake allocator smoke test with one fake MoE allocation
- validation failure tests for gaps/overlaps if quick to add

### Step 2 — Add `BlockSparseMLP.tp_import()` 2D branch

Implement `unit == "experts_channels"` as above.

Verification:

- py_compile
- load a tiny/mini model if possible
- inspect printed plan and module local ranges

### Step 3 — Mini4 sandwich correctness smoke

Use the MiniMax-M3 mini4 sandwich model/fixture first if the full model is slow to iterate:

- HF/source: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full-mini-4layer-sandwich`
- EXL3: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich`
- fixture: `tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json`

But remember: mini4 passing does not prove full model correctness.

### Step 4 — Full 3.0bpw validation

Required full-model command pattern:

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

Record:

- exact generated token IDs
- first mismatch if any
- prefill/decode throughput
- load time
- visible GPU names and caps
- placement YAML

### Step 5 — Profile if correctness is acceptable or close

Use:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python debug_tp_expert_parallel_forward.py \
  --decode-tokens 16 --use-per-device 88,28,21,21,21,21 \
  --tp-backend nccl --tp-dev-limits "" \
  --placement-yaml placement_ep3_tp2.yaml \
  --profile-bsm-phases
```

Look for:

- per-rank `gemm` balance
- device 5 GEMM behavior if included
- bcast/shared/allreduce cost
- whether decode is still synchronization-bound

---

## Initial placements to try

### Placement A: simple EP3 × TP2

```text
pair 0: cuda 0,1 experts 0..43, channels split 0..1536 / 1536..3072
pair 1: cuda 2,3 experts 43..86, channels split 0..1536 / 1536..3072
pair 2: cuda 4,5 experts 86..128, channels split 0..1536 / 1536..3072
```

This is the cleanest correctness test, but may expose GPU 5 if it still has the routed-GEMM issue.

### Placement B: pair GPU 5 with strongest GPU

Example after deciding actual device order:

```text
pair 0: cuda 0,5
pair 1: cuda 1,2
pair 2: cuda 3,4
```

This may mask device 5 by pairing it with RTX PRO 6000, but it may also cause imbalance if the pair waits on the slower half.

### Placement C: uneven experts, fewer on GPU-5 pair

Example:

```text
pair 0: cuda 0,1 experts 0..52
pair 1: cuda 2,3 experts 52..104
pair 2: cuda 4,5 experts 104..128
```

This reduces routed expert load on the pair containing device 5.

Correctness may differ by placement due reduction order/partitioning. Every placement needs full 64-token comparison.

---

## Success criteria

A useful EP × TP result should satisfy all of:

1. Full 64-token fixture exact match, or at minimum a clearly documented low-margin mismatch for follow-up.
2. Decode better than the current exact manual placement (`36.9 tok/s`) and ideally near or above layer-split (`46.49 tok/s`).
3. Prefill better than full MoE tensor-split (`~740-850 tok/s`) and ideally closer to default TP (`~1238 tok/s`).
4. Load time not dramatically worse than TP default/manual placement (~58s). Full `--moe-tensor-split` load was ~187-328s and is undesirable.
5. Phase profile shows no single-rank routed-GEMM straggler.

---

## Logging/commit requirements

After every run, update `experiment_result.md` with:

- date/time if known
- code state and placement YAML
- exact command
- model path
- runtime mode
- GPU env/device names/caps
- cache size, prompt/prefill tokens, decode tokens
- prefill/decode throughput and load time
- generated token IDs and correctness result
- conclusion and next action

Commit completed code/test/docs changes after validation.
