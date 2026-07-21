# HANDOVER: Segmented PP+TP topology — interleaved whole-layer and TP-layer segments

## Goal

Generalize the current `hybrid_pp_tp` implementation from:

```text
one TP2 segment at the front + one layer-split overflow tail
```

to a scoped, practical segmented topology:

```text
segment 0: whole layers on one GPU or layer-split device set
segment 1: TP layers on one GPU group
segment 2: whole layers on one GPU or layer-split device set
segment 3: TP layers on another GPU group
...
```

The purpose is to support larger future models and heterogeneous GPU pools while staying much simpler than full arbitrary DAG/model-parallel scheduling.

## Scope limit

Only two segment kinds are supported:

1. **Layer segment (`ls`)**
   - A contiguous range of full transformer layers loaded whole, one module per device, using the existing layer-split style execution.
   - No tensor-parallel reduce inside the segment.

2. **Tensor-parallel layer segment (`tp`)**
   - A contiguous range of full transformer layers loaded tensor-parallel across a fixed GPU group.
   - The group jointly owns the complete output of every layer in the segment.
   - Uses existing TP import/export, TP allocator, NCCL/native backend, and `moe_tensor_split` behavior.

Segments may interleave as needed:

```text
ls -> tp -> ls -> tp -> ls
```

or:

```text
tp -> ls -> tp
```

but every segment is a **contiguous layer range**, and execution is strictly sequential from embedding to lm_head.

## Important simplifying assumption

> A GPU already used by an earlier pipeline segment will not be reused by a later segment.

Example allowed:

```text
segment 0: tp devices [0,1]  layers 0..39
segment 1: tp devices [2,3]  layers 40..49
segment 2: ls devices [4]    layers 50..59 + norm + lm_head
```

Example disallowed for MVP:

```text
segment 0: tp devices [0,1]  layers 0..39
segment 1: ls devices [1,2]  layers 40..49   # reuses GPU 1
```

This greatly reduces memory ownership ambiguity, CUDA-context pressure, and cleanup complexity. Each GPU belongs to exactly one segment for model weights/KV cache ownership.

## Correctness invariant

Keep the hard rule learned from the failed pair-NCCL attempt:

> A reduce is correct if and only if the participating devices together own the complete output of the layer.

This topology preserves the invariant:

- `tp` segment: its GPU group owns the complete layer via TP shard plan, so its all-reduce is complete.
- `ls` segment: each layer is whole on one device, so no reduce is needed.
- segment boundary: handoff is always a full hidden state copied to the next segment's input device.

No segment is allowed to reduce across only a subset of devices that own partial output.

## Non-goals for MVP

Do **not** implement these in the first version:

- GPU reuse across segments
- per-layer non-contiguous placement
- multiple TP groups inside the same transformer layer
- expert-parallel routing across segment boundaries
- overlapping/pipelined batch scheduling
- automatic topology search
- arbitrary DAG execution

The MVP is sequential, contiguous, and explicit.

## Proposed topology config

Prefer YAML for readability and reproducibility:

```yaml
segments:
  - kind: tp
    name: fast_pair_front
    devices: [0, 1]
    layers: [0, 40]       # inner transformer layer range: inclusive start, exclusive end
    output_device: 0
    options:
      moe_tensor_split: true
      tp_backend: nccl
      tp_dev_limits:
        attn: 2
        moe: 2
        mlp: 2
        linear: 2

  - kind: tp
    name: mid_pair
    devices: [2, 3]
    layers: [40, 50]
    output_device: 2
    options:
      moe_tensor_split: true
      tp_backend: nccl
      tp_dev_limits:
        attn: 2
        moe: 2
        mlp: 2
        linear: 2

  - kind: ls
    name: tail
    devices: [4]
    layers: [50, 60]
    include_epilog: true  # final norm + lm_head
```

CLI can start with a single flag:

```bash
--segment-topology-yaml topology.yaml
```

Later, simple CLI sugar can be added for common patterns, but YAML should be the source of truth for experiments.

## Layer range semantics

Use **inner transformer layer indices** in config, not `self.modules` indices.

For MiniMax-M3:

```text
self.modules[0]      = embedding
self.modules[1..60]  = transformer layers 0..59
self.modules[61]     = final norm
self.modules[62]     = lm_head
```

So a topology range:

```yaml
layers: [40, 50]
```

means transformer layers 40 through 49, corresponding to module indices 41 through 50.

Rules:

- The embedding belongs to the first segment automatically.
- Final norm + lm_head belong to the last segment when `include_epilog: true`.
- Layer ranges must be contiguous overall and cover every inner layer exactly once.
- No gaps or overlaps.

## Loader architecture

Introduce a segment abstraction:

```python
@dataclass
class ModelSegment:
    kind: Literal["tp", "ls"]
    name: str
    layer_start: int
    layer_end: int
    modules: list
    fwd_modules: list
    devices: list[int]
    output_device: int | None
    tp_context: TPContext | None
```

And a reusable TP context:

```python
@dataclass
class TPContext:
    active_devices: list[int]
    output_device: int
    mp_children: list
    mp_parent_conn: list
    mp_child_conn: list
    producer: SMProducer
    plan: dict
    backend: str
```

Current TP state is singleton on `Model`:

```python
self.active_devices
self.mp_children
self.mp_parent_conn
self.tp_output_device
self.tp_producer
self.plan
```

Segmented topology needs those moved into `TPContext`, then TP helpers accept a context argument:

```python
forward_tp(ctx, x, params, ..., return_hidden=True)
_load_tp(ctx, modules, ...)
unload_tp(ctx)
```

MVP implementation can reduce churn by first wrapping the existing singleton fields with save/restore around each TP segment load/forward, but the cleaner target is real `TPContext` objects.

## Loading flow

Pseudo-code:

```python
def _load_segmented(self, topology):
    segments = compile_topology_to_segments(topology)
    validate_no_gpu_reuse(segments)
    validate_contiguous_layer_coverage(segments)

    for segment in segments:
        if segment.kind == "tp":
            ctx = create_tp_context_for_segment(segment.devices, segment.output_device)
            load_tp_segment(ctx, segment.modules, close_stc=False)
            segment.tp_context = ctx
        else:
            load_ls_segment(
                segment.modules,
                segment.devices,
                initial_dummy_shape=hidden_state_shape_if_not_first_segment(),
            )

    config.stc.close()
    self.segments = segments
    self.output_device = final_lm_head.device
```

### Dummy state during load

Only the first segment starts from token IDs because it includes the embedding.

Every later segment starts from a hidden-state dummy tensor:

```python
shape = (1, max_chunk_size, config.hidden_size)
dtype = torch.float   # MiniMax-M3 residual stream
```

This is the same fix used in current `hybrid_pp_tp`.

## Forward execution

Execution is sequential over segments:

```python
def forward_segmented(self, input_ids, params):
    x = self.prepare_inputs(input_ids, params)

    for segment in self.segments:
        if segment.kind == "tp":
            x = forward_tp_segment(segment.tp_context, x, params, return_hidden=True)
            restore_params_for_next_segment(params)
        else:
            x = forward_ls(x, params, fwd_modules=segment.fwd_modules)

    return x
```

Every TP segment returns the full hidden state only from its output device. The next segment's first module does the normal `prepare_for_device()` copy.

## Prefill execution

Prefill is the subtle part.

For any segment **before** the global last KV-bearing layer, run the segment as a **full forward**, not as early-stop prefill. This is required because the next segment needs the full residual stream.

Only the segment containing the true global last KV layer may use the standard prefill early-stop behavior.

Pseudo-code:

```python
def prefill_segmented(self, input_ids, params):
    x = self.prepare_inputs(input_ids, params)

    for segment in self.segments:
        if segment.is_before_global_last_kv:
            x = run_full_forward_segment(segment, x, params)  # writes KV by seqlen, returns hidden
        elif segment.contains_global_last_kv:
            if segment.kind == "tp":
                # Optional optimization later. MVP can still run full forward for correctness.
                x = run_full_forward_segment(segment, x, params)
            else:
                prefill_ls(x, params, fwd_modules=segment.fwd_modules)
            break
        else:
            break
```

For MVP, the simplest always-correct rule is:

- All TP segments run as full forward during prefill.
- The final LS segment uses `prefill_ls` if it contains the global last KV layer.
- If the final segment is TP, it may run full forward too; this is correct but may waste final norm/lm_head compute if epilog is included.

## Params mutation issue

TP dispatch mutates `params` in-place:

- `cache` object -> `id(cache)`
- CPU tensors -> shared-memory handles
- output pseudo-worker receives tensors and overwrites params with CUDA tensors
- TP-only keys like `backend` are injected

Every TP segment must snapshot/restore the keys needed by later non-TP segments:

```python
PARAM_KEYS_TO_RESTORE = (
    "cache",
    "block_table",
    "cache_seqlens",
    "positions",
    "position_ids",
    "indexed_embeddings",
)
```

This is already solved in current `hybrid_pp_tp`; segmented topology should reuse that helper.

## Cache ownership

The cache object remains global and keyed by module/layer.

- TP segment layers own sharded KV cache in their segment workers.
- LS segment layers own whole KV cache tensors on their assigned device.
- Because layer ranges do not overlap, cache ownership does not overlap.

Important follow-up: cache utility methods must dispatch to **all TP contexts**, not only one:

```python
tp_cache_page_copy(...)
tp_rotate_cache_pages(...)
recurrent cache ops, if used later
```

For MiniMax-M3 this mainly means page copy/rotation for speculative or paged-cache management.

## Device reuse restriction

Validation should reject GPU reuse:

```python
used = set()
for segment in segments:
    overlap = used & set(segment.devices)
    if overlap:
        raise ValueError(f"GPU(s) reused across segments: {sorted(overlap)}")
    used.update(segment.devices)
```

This means each segment can own its CUDA memory and worker context independently.

If future hardware requires reuse, treat it as a separate project.

## Implementation steps

### Phase 1 — topology parser + segment compiler

- Add `--segment-topology-yaml` to bench and `model_init.py`.
- Parse YAML into segment specs.
- Validate:
  - segment kinds in `{tp, ls}`
  - no GPU reuse
  - layer ranges contiguous and complete
  - first segment includes embedding implicitly
  - last segment includes epilog
  - TP `output_device` in segment devices

### Phase 2 — minimal segmented loader using current singleton TP internals

Fastest path:

- Reuse `_load_tp` by temporarily installing segment devices into `self.active_devices`.
- After each TP segment load, save a lightweight object holding:
  - reordered active devices
  - mp children/conns
  - producer
  - plan
  - output device
- Clear singleton fields before loading the next TP segment.

This is less elegant but proves the topology without fully refactoring TP internals first.

Risk: current `destroy_tp_context`, `forward_tp`, and cache ops assume singleton fields. Need wrappers that restore the segment context before dispatch.

### Phase 3 — proper `TPContext` refactor

Move TP singleton state out of `Model` into `TPContext`:

```python
self.tp_contexts: list[TPContext]
```

Change TP helpers to accept `ctx`:

```python
create_tp_context(ctx)
destroy_tp_context(ctx)
forward_tp(ctx, ...)
_load_tp(ctx, ...)
tp_worker_dispatch(ctx, ...)
```

This is the clean long-term architecture.

### Phase 4 — segmented forward/prefill

- Add `forward_segmented` / `prefill_segmented`.
- Dispatch from `forward()` / `prefill()` when `self.loaded_segmented`.
- Reuse `forward_ls(..., fwd_modules=segment.fwd_modules)`.
- Reuse TP `return_hidden=True` boundary behavior.

### Phase 5 — cache fanout

Update TP cache management methods to loop over all TP contexts:

```python
for ctx in self.tp_contexts:
    ctx.tp_cache_page_copy(...)
```

Layer-split modules continue to manage their own cache tensors directly.

## Testing plan

### Mini4 sandwich first

Use the golden mini4 sandwich model for cheap correctness checks:

- EXL3: `/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich`
- Example topology:

```yaml
segments:
  - kind: tp
    devices: [0, 1]
    layers: [0, 2]
    output_device: 0
    options: { moe_tensor_split: true, tp_backend: nccl }
  - kind: ls
    devices: [2]
    layers: [2, 4]
    include_epilog: true
```

Compare dense and sparse `hybrid` mode tokens against current layer-split.

### Full model correctness

Use:

```text
/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090
```

Recommended initial topology:

```yaml
segments:
  - kind: tp
    devices: [0, 1]
    layers: [0, 40]
    output_device: 0
    options: { moe_tensor_split: true, tp_backend: nccl }
  - kind: tp
    devices: [2, 3]
    layers: [40, 50]
    output_device: 2
    options: { moe_tensor_split: true, tp_backend: nccl }
  - kind: ls
    devices: [4]
    layers: [50, 60]
    include_epilog: true
```

Only use this exact topology if devices and VRAM fit. Otherwise start with two segments and add the second TP segment later.

Compare greedy tokens to current layer-split at:

- 2k
- 8k
- 16k
- 32k

Do not trust old saved references blindly; if a saved reference disagrees, rerun current layer-split and compare against that.

### Speed checks

Record:

- prefill tok/s
- decode tok/s
- prompt length
- cache size
- prefill chunk size
- layer ranges
- devices per segment
- generated token IDs

Per project rule, never report speed as success unless correctness is also noted.

## Expected benefits

This design allows future larger models to use all available GPUs more flexibly:

```text
front: fast TP pair
middle: slower TP pair
tail: whole-layer overflow
```

without solving full arbitrary distributed model execution.

It should preserve correctness because each segment is locally one of the two already-proven-correct modes:

- complete layer via TP group reduce
- complete whole layer on one device

and segment boundaries always pass a full hidden state.

## Status (2026-06-23)

Phases 1, 2, and 4 are implemented (YAML parser + segment compiler + validation; minimal segmented
loader using current singleton TP internals wrapped in saved `TPContext`s; segmented
forward/prefill/cache-fanout). See `experiment_result.md` for the full result. Summary:

- **Supported and validated:** exactly one `tp` segment (placed anywhere) + any number of `ls` segments
  (e.g. `tp -> ls -> ls`). On the mini4 sandwich model this produces greedy tokens byte-identical to the
  proven `hybrid_pp_tp` path in dense and hybrid sparse modes.
- **NOT supported:** multiple `tp` segments (e.g. `tp -> tp -> ls`, or vLLM-style `pp3 tp2`). This deadlocks
  on both `native` and `nccl` because each TP segment's output device runs in the main process as an
  in-process pseudo-worker, and one process can host only one NCCL *default* process group / one native C
  `pg` global context. A fail-fast guard rejects >1 `tp` segment. This is the remaining Phase 3 work.

## Open questions

1. **RESOLVED:** Final norm + lm_head must be in the final segment (`include_epilog: true`, enforced by
   validation); they are never placed in a TP segment in the MVP.
2. **RESOLVED:** `ls` means autosplit over its device list (reuses `_load_autosplit`); per-layer explicit
   placement is out of scope.
3. **RESOLVED (negative):** both `nccl` and `native` are blocked for multi-TP for the same reason
   (single-process-hosts-one-coordinator). Backend choice does not change how many TP segments can be hosted.
4. **RESOLVED:** minimal singleton context save/restore was implemented first (Phase 2). A full `TPContext`
   refactor (Phase 3) is only needed to unlock multi-TP.
5. Still open: per-segment bpw quant variants.

## Recommendation

Implement the MVP in this order:

1. YAML topology parser + validation.
2. Segment compiler from inner-layer ranges to module/fwd-module ranges.
3. Minimal multi-segment execution using current TP internals wrapped into saved segment contexts.
4. Validate mini4 dense/sparse.
5. Validate full model at 2k/8k/16k/32k against current layer-split.
6. Only then refactor into a clean `TPContext` abstraction if the prototype proves useful.

This keeps scope limited to the requested two building blocks — whole layers and TP layers — while enabling the practical interleaving needed for larger future models.
