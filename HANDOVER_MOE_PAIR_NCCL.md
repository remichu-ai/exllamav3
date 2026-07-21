# HANDOVER: Per-Pair NCCL Process Groups for MoE moe_ep_tp

## Goal

Replace the global 4-GPU NCCL all-reduce in MoE layers with per-pair 2-GPU all-reduce. Currently every `BlockSparseMLP` forward calls `dist.all_reduce()` on the global process group (all GPUs), even when the GPUs are partitioned into independent expert pairs. This adds unnecessary latency, especially hurting decode speed (latency-bound tiny tensors).

## Current state

At `block_sparse_mlp.py:1160-1170`:

```python
if self.tp_reduce:
    params["backend"].all_reduce(
        final_hidden_states,
        (self.intermediate_size > 0 and self.num_local_experts > 0) or bool(self.shared_experts),
        tag = "moe"
    )
```

`params["backend"]` is the global `TPBackendNCCL` (or native fallback). Its `all_reduce` calls `dist.all_reduce(tensor, async_op=False)` on the single global process group containing all active devices. Even GPUs with zero contribution participate.

## Proposed design

Create one NCCL sub-group per unique expert range in the `moe_ep_tp` placement. BlockSparseMLP on each device stores a reference to its pair group and uses `dist.all_reduce(tensor, group=pair_group)` directly instead of going through the global backend.

Example with `CUDA_VISIBLE_DEVICES=0,3,1,2` (6000#1, 6000#2, 3090, 4090):

```
Global group: [0, 1, 2, 3]  ← used for attention/MLP/lm_head
Pair "0-111":  [0, 1]       ← 6000s MoE all-reduce
Pair "112-127":[2, 3]       ← 3090+4090 MoE all-reduce
```

## Files to modify

### 1. `exllamav3/model/model_tp_alloc.py`

After `apply_tp_placement_overrides()` returns, detect pairs from the moe_ep_tp plan entries and augment each entry with `pair_group_ranks`.

**Where**: Add after line 435 in `model_tp.py` (`_load_tp`), or as a separate function called from there.

**What**: 
- Iterate `allocator.components` for components with `limit_key == "moe"`
- For each, collect `(expert_first, expert_last)` → list of devices from the plan
- For each unique expert range with ≥2 devices, create a pair key (sorted tuple of device ranks)
- Augment the 5-tuple plan entry to a 6-tuple: `(*existing_5, pair_ranks_tuple)`
- Return a `moe_pair_groups` dict: `{pair_ranks_tuple: [device, ...], ...}`

**Pseudocode**:

```python
def detect_moe_pairs(allocator, plan, active_devices):
    """Detect MoE pairs from moe_ep_tp placement, augment plan entries with pair ranks."""
    moe_pair_groups = {}  # {ranks_tuple: [devices]}
    
    for component in allocator.components:
        if component.limit_key != "moe":
            continue
        
        # Collect (expert_range) → [devices]
        range_to_devices = {}
        for device in active_devices:
            entry = plan[device].get(component.key)
            if entry is None:
                continue
            if len(entry) == 5:  # moe_ep_tp: (expert_first, expert_last, channel_first, channel_last, unit)
                expert_range = (entry[0], entry[1])
                range_to_devices.setdefault(expert_range, []).append(device)
        
        # Create pairs and augment plan
        for expert_range, devices in range_to_devices.items():
            ranks_tuple = tuple(sorted(devices))
            if len(devices) > 1 and ranks_tuple not in moe_pair_groups:
                moe_pair_groups[ranks_tuple] = list(devices)
            
            # Augment each device's plan entry with pair ranks
            for device in devices:
                plan[device][component.key] = plan[device][component.key] + (ranks_tuple,)
    
    return moe_pair_groups if moe_pair_groups else None
```

### 2. `exllamav3/model/model_tp_fn.py`

Add a worker function to create NCCL sub-groups.

**Add** (after existing worker functions, ~line 169):

```python
def mp_create_moe_pair_groups(local_context, moe_pair_groups):
    """Create NCCL sub-process-groups for MoE expert pairs.
    
    Args:
        local_context: Worker local context dict
        moe_pair_groups: {ranks_tuple: [device, ...], ...} from detect_moe_pairs()
    """
    device = local_context["device"]
    if device < 0:
        return  # CPU process, skip
    
    import torch.distributed as dist
    
    local_context["moe_pair_groups"] = {}
    for ranks_tuple, ranks in moe_pair_groups.items():
        if device in ranks:
            group = dist.new_group(ranks)
            local_context["moe_pair_groups"][ranks_tuple] = group
```

`dist.new_group(ranks)` creates a new NCCL process group using the **global** ranks (not per-CUDA_VISIBLE_DEVICES). Since we're already in the process group with correct global ranks from `init_process_group`, this should work directly — the `ranks` here are indices into the existing global group, which matches our `active_devices` list.

### 3. `exllamav3/model/model_tp.py`

In `_load_tp()`, after applying placement overrides and before dispatching `mp_set_plan` + `mp_model_append`, detect pairs and create groups.

**Where**: Between the `apply_tp_placement_overrides` call (line ~435) and the `tp_worker_dispatch_wait_multi(..., mp_set_plan, ...)` call (line ~436).

**Change**:

```python
# After: self.plan = apply_tp_placement_overrides(allocator, self.plan, tp_placement_yaml, active_devices)
# Add:
moe_pair_groups = detect_moe_pairs(allocator, self.plan, active_devices)
if moe_pair_groups:
    self.tp_worker_dispatch_wait_multi(
        self.active_devices,
        mp_create_moe_pair_groups,
        (moe_pair_groups,)
    )
# Then continue with existing: self.tp_worker_dispatch_wait_multi(self.active_devices, mp_set_plan, ...)
```

### 4. `exllamav3/modules/block_sparse_mlp.py`

#### 4a. In `tp_import` (static method, ~line 1276)

After the `experts_channels` branch creates the module, store the pair group on it.

**Current code** (~line 1340-1347):
```python
elif unit == "experts_channels":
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

**Change** to also capture pair_group:

```python
elif unit == "experts_channels":
    num_local_experts = expert_last - expert_first
    gu_split = (True, channel_first, channel_last)
    d_split = (False, channel_first, channel_last)
    exported["kwargs"]["intermediate_size"] = channel_last - channel_first
    gates = [_import_i_split("gates", i, gu_split) for i in range(expert_first, expert_last)]
    ups = [_import_i_split("ups", i, gu_split) for i in range(expert_first, expert_last)]
    downs = [_import_i_split("downs", i, d_split) for i in range(expert_first, expert_last)]
    routing_first = expert_first
    routing_last = expert_last
    # Extract pair group ranks from augmented plan entry (6th element)
    pair_ranks = entry[5] if len(entry) >= 6 else None
```

Then after module creation (~line 1359), store the pair group:

```python
# After: module = BlockSparseMLP(config=None, **exported["kwargs"], ...)
# Add:
if pair_ranks is not None:
    module.moe_pair_group = local_context.get("moe_pair_groups", {}).get(pair_ranks)
else:
    module.moe_pair_group = None
```

#### 4b. Add `moe_pair_group` attribute to `__init__`

In `BlockSparseMLP.__init__`, add (near where `self.tp_reduce = False` at line 516):

```python
self.tp_reduce = False
self.moe_pair_group = None  # NCCL process group for pair-wise MoE all-reduce
```

#### 4c. In forward method (~line 1160)

Replace the global all-reduce with pair-group all-reduce when available.

**Current**:
```python
# Output reduction
if self.tp_reduce:
    if _prof:
        _ar_s = torch.cuda.Event(enable_timing = True); _ar_e = torch.cuda.Event(enable_timing = True)
        _ar_s.record()
    params["backend"].all_reduce(
        final_hidden_states,
        (self.intermediate_size > 0 and self.num_local_experts > 0) or bool(self.shared_experts),
        tag = "moe"
    )
    if _prof:
        _ar_e.record()
        bsm_phase_record_event("allreduce", self.device, _ar_s, _ar_e)
```

**Replace with**:
```python
# Output reduction
if self.tp_reduce:
    if _prof:
        _ar_s = torch.cuda.Event(enable_timing = True); _ar_e = torch.cuda.Event(enable_timing = True)
        _ar_s.record()
    if self.moe_pair_group is not None:
        # Use pair-specific NCCL group: only synchronizes within the expert pair
        dist.all_reduce(final_hidden_states, group=self.moe_pair_group, async_op=False)
    else:
        # Fallback: global all-reduce (for non-paired MoE or native backend)
        params["backend"].all_reduce(
            final_hidden_states,
            (self.intermediate_size > 0 and self.num_local_experts > 0) or bool(self.shared_experts),
            tag = "moe"
        )
    if _prof:
        _ar_e.record()
        bsm_phase_record_event("allreduce", self.device, _ar_s, _ar_e)
```

#### 4d. Add import at top of file

Ensure `torch.distributed` is importable. Add near the other imports (~line 1-30):

```python
import torch.distributed as dist
```

(Or use lazy import inside the forward method if preferred, but top-level is cleaner.)

## Edge cases

### 1. No moe_ep_tp placement (flat moe_tensor_split)
`detect_moe_pairs()` returns `None`. No plan entries are augmented. `moe_pair_group` remains `None` on all modules. Global all-reduce used. **No behavior change.**

### 2. Single-GPU MoE (all experts on one GPU)
Expert ranges that only appear on 1 device → no pair group created. `tp_reduce` already correctly handles this (if only 1 GPU has all channels, `tp_reduce` might already be False). **No behavior change.**

### 3. Native backend (non-NCCL)
`dist.new_group` is NCCL-specific. For native backend, `detect_moe_pairs` still returns pairs, but `mp_create_moe_pair_groups` would need `dist.new_group(ranks, backend="gloo")` or similar. Since we always use NCCL for TP, this is **not a concern for now**. If needed later, the native path already falls through to the global `params["backend"].all_reduce()`.

### 4. Mixed attention/MLP on 6000s only (attn=2, mlp=2)
Attention and MLP all-reduce still uses the global group (via `params["backend"].all_reduce()`). GPUs 2,3 contribute zeros. This is fine — only MoE all-reduce is optimized. If attention/MLP isolation is also needed, a separate process group for GPUs 0,1 could be created similarly, but that's out of scope for this handover.

### 5. Shared experts
`shared_experts` modules use `tp_import_no_reduce` with `skip_reduction=True`. They don't call all-reduce at all. **No behavior change.**

## Validation plan

### 1. Unit test: detect_moe_pairs
Write a test in `tests/test_tp_alloc.py` (or new file) that verifies:
- moe_ep_tp plan entries are augmented with 6th tuple element
- pair groups match expected device groupings
- non-moe components unchanged
- flat moe_tensor_split (no placement YAML) returns None

### 2. Smoke test: load + generate
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,1,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 4096 --min-prompt-tokens-list 2048 --modes hybrid \
  --decode-tokens 16 --warmups 0 --repeats 1 \
  --use-per-device 86,86,21,21 \
  --max-chunk-size 2048 --prefill-chunk-size 2048 \
  --tensor-p --tp-backend nccl --tp-output-device 0 --moe-tensor-split \
  --tp-dev-limits "attn=2,moe=4,mlp=2,linear=2" \
  --placement-yaml runs/moe_paired_placement.yaml \
  --save-tokens runs/tp_moe_pair_nccl_2k_test
```

Verify:
- Loads without error
- Tokens match baseline (`[758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]`)
- No OOM or NCCL errors

### 3. Speed comparison (warmed)
Run with warmups=1, repeats=3 to get stable numbers. Compare against:
- 2× 6000 baseline: prefill ~1064 tok/s, decode ~57.5 tok/s
- 4-GPU paired without pair-NCCL: prefill 951 tok/s, decode 21.7 tok/s

**Target**: decode speed should approach the 2×6000 baseline (57.5 tok/s) since MoE pairs now only synchronize 2 GPUs. Prefill should also improve slightly (951 → closer to 1064).

### 4. Long context check
Once 2k passes, test at 8k, 16k, 32k to ensure no memory or correctness regressions.

## Reversion / safety

The change is backward-compatible:
- If `moe_pair_group is None` → global all-reduce used (existing behavior)
- If no placement YAML → `detect_moe_pairs` returns None → no sub-groups created
- The 6th tuple element in plan entries is only present after `detect_moe_pairs` runs; existing code that destructures into 5 elements only sees it in moe_ep_tp context

## Files summary

| File | Change | Lines affected |
|---|---|---|
| `model_tp_alloc.py` | Add `detect_moe_pairs()` function | ~30 new |
| `model_tp.py` | Call `detect_moe_pairs`, dispatch pair group creation | ~10 new |
| `model_tp_fn.py` | Add `mp_create_moe_pair_groups()` worker function | ~15 new |
| `block_sparse_mlp.py` | Import dist, store pair group, use in forward | ~15 modified |
