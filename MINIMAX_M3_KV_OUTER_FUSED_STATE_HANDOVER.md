# MiniMax-M3 KV-Outer Fused-State Handover

Date: 2026-06-21

This handover is for the next session to continue after commit:

```text
33184f2 Add gated fused MiniMax-M3 KV-outer prefill
```

The previous session implemented a **gated direct per-query fused KV-outer prefill path**. It is correct on the sandwich minimodel but slightly slower in warmed 32k mini profiling because it does not preserve KV-block reuse. The next recommended task is an advanced **slot-serial fused-state KV-outer** path that preserves KV reuse while avoiding the huge `partial_out` / `partial_lse` workspaces.

## Required first reads

In the new session, read these files before coding:

```text
MINIMAX_M3_KV_OUTER_FUSED_HANDOVER.md
experiment_result.md
exllamav3/modules/minimax_m3_sparse_attn.py
exllamav3/modules/attn.py
tests/test_minimax_m3_sparse_attn.py
```

Also inspect the latest commit:

```bash
git show --stat 33184f2
git show --name-only 33184f2
```

Use `read`/`grep` tools for repo file inspection, and `bash` for git/test commands.

## Mandatory repo instructions

This repo requires:

- Log every experiment/test/benchmark in `experiment_result.md`.
- Do not report speed success without correctness.
- Use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for MiniMax-M3 ExLlamaV3 runs.
- Prefer GPU:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Verify logs show:

```text
NVIDIA RTX PRO 6000 Blackwell Workstation Edition
```

- Commit completed validated changes.
- Keep dense or `hybrid` as stable baseline unless a newer logged result proves another mode is both faster and correct.
- `hybrid_kv_outer` remains experimental.

## Current implemented state

Commit `33184f2` added:

### `exllamav3/modules/minimax_m3_sparse_attn.py`

New direct fused path:

```python
_minimax_m3_sparse_prefill_kv_outer_fused_query_kernel
minimax_m3_sparse_attention_prefill_kv_outer_fused_triton
```

Characteristics:

- Grid: `(total_q, num_kv_heads)`.
- One Triton program per `(query_global, kv_head)`.
- Loops directly over `topk` slots.
- Preserves duplicate top-k semantics by looping slots exactly as stored.
- Updates paged K/V cache before attention.
- Avoids `partial_out` and `partial_lse`.
- Prints profile lines:

```text
KV_OUTER_FUSED_PROFILE layer ... cache_update_ms ... fused_ms ... total_ms ...
```

### `exllamav3/modules/attn.py`

The existing aligned `hybrid_kv_outer` branch now uses a parameter gate:

```python
params.get("minimax_m3_sparse_kv_outer_fused", False)
```

Default behavior remains the old two-kernel partial+merge KV-outer path.

### Scripts

Added CLI flag:

```text
--sparse-kv-outer-fused
```

to:

```text
util/compare_minimax_m3_exl3_hf_reference.py
util/profile_minimax_m3_hybrid_kv_outer.py
```

### Tests

Added a focused lower-level test comparing direct fused vs two-kernel KV-outer with:

- duplicate top-k blocks
- nonzero prefix/cache length
- `deduplicate_blocks=False`

## Results from previous session

See the latest entry in `experiment_result.md` for full details.

### Unit tests

Command:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m pytest \
  tests/test_minimax_m3_sparse_attn.py tests/test_minimax_m3_runtime_toggles.py -q
```

Result:

```text
30 passed
```

### Mini generation correctness

Model:

```text
/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich
```

Reference:

```text
tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json
```

Direct fused `hybrid_kv_outer` matches `hybrid` generated SHA at:

```text
8193, 16385, 32769
```

At `16385`, both exact-match HF.

At `8193` and `32769`, both share the known HF mismatch at step 0, so the mismatch is not KV-outer-specific.

### Warmed mini profile at 32769 input / 32768 prefill

Command used:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/profile_minimax_m3_hybrid_kv_outer.py \
  --seq-len 32769 --modes hybrid,hybrid_kv_outer --profile-layer all --warmups 1 --use-per-device 80 \
  --sparse-kv-outer-fused \
  --output runs/mini4_sandwich_profile_fused_kv_outer_32769_20260621.json
```

Result:

```text
PROFILE_TOTAL {"mode": "hybrid", "prefill_tokens": 32768, "prefill_s": 0.996983, "prefill_tok_s": 32867.158}
PROFILE_TOTAL {"mode": "hybrid_kv_outer", "prefill_tokens": 32768, "prefill_s": 1.020237, "prefill_tok_s": 32118.028}
```

Sparse layer profile:

```text
Q_OUTER_PROFILE layer 2 gqa_kernel_ms=24.157
Q_OUTER_PROFILE layer 3 gqa_kernel_ms=24.317
KV_OUTER_FUSED_PROFILE layer 2 cache_update_ms 0.179 fused_ms 24.195 total_ms 24.397
KV_OUTER_FUSED_PROFILE layer 3 cache_update_ms 0.178 fused_ms 24.477 total_ms 24.682
```

Conclusion: the direct fused path is correct and removes large workspaces, but is slightly slower because it reloads K/V blocks for every query and loses true KV-block reuse.

## Why direct fused is slower

The old two-kernel `hybrid_kv_outer` path is true KV-outer:

1. Build reverse index / KV-block tiles.
2. Load one selected K/V block and reuse it across multiple queries.
3. Write local softmax partials to `partial_out` and `partial_lse`.
4. Merge partials by LSE weighting.

The direct fused path:

1. One program per `(query, kv_head)`.
2. Loops over that query's top-k blocks.
3. Avoids partial workspaces.
4. But repeatedly reloads the same K/V blocks for many nearby queries.

So it trades lower workspace traffic for worse K/V reuse, more global memory reads, and more per-program overhead. On mini 32k, those costs exceed the saved merge/workspace traffic.

A true fused KV-outer design should preserve KV reuse while avoiding the huge partial workspaces.

## Next design: slot-serial fused-state KV-outer

Recommended next implementation: add a **second gated path**, do not replace old paths.

Suggested gate:

```python
params["minimax_m3_sparse_kv_outer_fused_state"] = True
```

Do not reuse `minimax_m3_sparse_kv_outer_fused`; keep it for the direct per-query fused path.

Suggested new lower-level function:

```python
@torch.no_grad()
def minimax_m3_sparse_attention_prefill_kv_outer_fused_state_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cache: CacheLayer | Cache,
    cache_idx: int,
    cache_instance: int | None,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    topk: torch.Tensor,
    sparse_block_size: int,
    causal: bool = True,
    sm_scale: float | None = None,
    block_q: int = 4,
    block_d: int | None = None,
    deduplicate_blocks: bool = False,
    profile: bool = False,
) -> torch.Tensor:
    ...
```

Potential new kernels:

```python
_minimax_m3_sparse_prefill_kv_outer_state_init_kernel
_minimax_m3_sparse_prefill_kv_outer_state_update_kernel
_minimax_m3_sparse_prefill_kv_outer_state_finalize_kernel
```

The init kernel may be avoided by allocating zero/filled tensors from PyTorch, but explicit Triton init may be faster/cleaner for repeated profiling.

## Core algorithm

Allocate compact state:

```text
state_m   [total_q, group_size]                  fp32, init -inf
state_l   [total_q, group_size]                  fp32, init 0
state_acc [total_q, group_size, head_dim]        fp32 initially for correctness
```

Then process top-k slots serially:

```text
for slot in range(topk_blocks):
    build reverse index / KV-block tiles for only this slot
    launch state update kernel over KV-block tiles

finalize:
    out = state_acc / state_l
```

Important property:

- For a fixed slot, each query contributes to exactly one selected sparse block.
- Therefore, no two programs update the same query for the same slot.
- Launches are ordered slot by slot, so slot `s + 1` sees state after slot `s`.
- No atomics are needed.
- Duplicate top-k blocks are preserved naturally: if slot 0 and slot 1 both contain the same block, the block is processed twice and contributes duplicate mass, matching current default semantics.

This is not a single kernel, but it is a fused-state reduction that avoids the huge per-slot partial-output workspace while preserving KV-block reuse.

## State update math

For each tile containing one `(batch, sparse_block)` and up to `BLOCK_Q` queries that selected that block at the current slot:

Current state for each query/head group:

```text
old_m = state_m[query, h]
old_l = state_l[query, h]
old_acc = state_acc[query, h, d]   # unnormalized accumulator
```

Compute local block scores using base-2 exp exactly like current kernels:

```python
scores = tl.dot(q_rows, k_tile) * (scale * 1.4426950408889634)
block_m = tl.max(scores, axis=1)
p = tl.exp2(scores - block_m[:, None])
block_l = tl.sum(p, axis=1)
block_acc = tl.dot(p.to(v_tile.dtype), v_tile)  # unnormalized
```

Online merge:

```text
new_m = max(old_m, block_m)
alpha = exp2(old_m - new_m)       # 0 if old_m is -inf
beta = exp2(block_m - new_m)      # 0 if block_m is -inf
new_l = old_l * alpha + block_l * beta
new_acc = old_acc * alpha + block_acc * beta
```

Store back `new_m`, `new_l`, `new_acc`.

Finalize:

```text
out = state_acc / state_l
```

Use zero output if `state_l == 0`.

## Reverse index builder options

Existing builder:

```python
_minimax_m3_build_kv_outer_tiles(topk[index_head], batch, query_len, max_sparse_blocks, block_q, deduplicate_blocks)
```

currently consumes all top-k slots and returns:

```text
tile_keys, tile_starts, row_offsets, sorted_queries, sorted_slots
```

For slot-serial fused-state, prefer adding a slot-specific builder, e.g.:

```python
def _minimax_m3_build_kv_outer_slot_tiles(
    topk_head: torch.Tensor,
    slot: int,
    batch: int,
    query_len: int,
    max_sparse_blocks: int,
    block_q: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    ...
```

It only considers:

```python
blocks = topk_head[:, slot]
query_ids = torch.arange(total_q)
batch_ids = query_ids // query_len
valid = (blocks >= 0) & (blocks < max_sparse_blocks) & (batch_ids < batch)
```

Then sort by:

```python
sort_keys = batch_ids * max_sparse_blocks + blocks
```

Return something like:

```text
tile_keys, tile_starts, row_offsets, sorted_queries
```

No `sorted_slots` is needed because slot is fixed.

Do **not** deduplicate within a slot unless explicitly requested. Within one slot, duplicates per query are impossible because a query has only one block in that slot. Across slots, duplicates must be preserved by processing slots serially.

If adding `deduplicate_blocks=True` support to fused-state, be careful: it would need cross-slot query/block deduplication and may not match default runtime. It is acceptable to initially only support `deduplicate_blocks=False` and raise or fallback otherwise.

## Kernel shape recommendation

Start with similar tile shape as existing two-kernel partial path:

```text
BLOCK_Q = block_q default 4
BLOCK_H = next_power_of_2(group_size)  # MiniMax-M3 full/mini: 16
BLOCK_D = head_dim                    # 128 for MiniMax-M3
BLOCK_N = sparse_block_size           # 128
```

State update kernel grid:

```text
(tile_keys.numel(), num_kv_heads)
```

For each program:

```text
tile_id = tl.program_id(0)
kv_head = tl.program_id(1)
row_key = tile_keys[tile_id]
batch = row_key // max_sparse_blocks
sparse_block = row_key - batch * max_sparse_blocks
start = tile_starts[tile_id]
queries = sorted_queries[start + arange(0, BLOCK_Q)]
```

Then:

- Load `q[query, first_q_head:first_q_head+group_size, :]`.
- Load K/V block once.
- Apply causal mask:

```text
visible_len = cache_seqlens[batch] + query_offset + 1
token_pos < visible_len
```

- Load old `state_m/l/acc` for those queries/head group.
- Online update and store state.

Important addressing: preserve current paged K/V addressing from the existing partial kernel:

```python
block_start = sparse_block * sparse_block_size
page = block_start // PAGE_SIZE
page_off = block_start - page * PAGE_SIZE
phys = block_table[batch, page]

k_ptrs = k_cache + (((phys * PAGE_SIZE + page_off + offs_n[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
v_ptrs = v_cache + (((phys * PAGE_SIZE + page_off + offs_n[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
```

## Dtype recommendation

Start with correctness:

```text
state_m: fp32
state_l: fp32
state_acc: fp32
```

This increases state traffic, but avoids subtle drift while validating.

After correctness is proven, consider:

```text
state_acc: fp16/bf16
state_m/l: fp32
```

But do not optimize dtype before generation correctness is stable.

## Expected tradeoffs

Compared to current two-kernel KV-outer:

Current workspace:

```text
partial_out: topk_blocks * total_q * group_size * head_dim * fp16
partial_lse: topk_blocks * total_q * group_size * fp32
```

Fused-state workspace:

```text
state_acc: total_q * group_size * head_dim * fp32 initially
state_m/l: total_q * group_size * fp32
```

It removes the 16x top-k multiplier from the largest workspace but writes/reads `state_acc` once per slot. On full model, the smaller workspace may help more than on mini.

Compared to direct fused:

- Should restore KV reuse.
- Should reduce repeated K/V global reads.
- May be faster if state traffic does not dominate.

## Validation plan

### 1. Unit/lower-level correctness

Add focused tests in:

```text
tests/test_minimax_m3_sparse_attn.py
```

Suggested tests:

1. Fused-state matches old two-kernel KV-outer with duplicate top-k across slots.
2. Include nonzero `cache_seqlens` / prefix.
3. Include batch 2.
4. Compare to direct fused too, if convenient.

Run:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m pytest \
  tests/test_minimax_m3_sparse_attn.py tests/test_minimax_m3_runtime_toggles.py -q
```

Baseline before fused-state: `30 passed`.

### 2. Mini generation correctness

Add CLI support only if needed, e.g.:

```text
--sparse-kv-outer-fused-state
```

to:

```text
util/compare_minimax_m3_exl3_hf_reference.py
util/profile_minimax_m3_hybrid_kv_outer.py
```

Run first at `16385`:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 16385 \
  --modes hybrid,hybrid_kv_outer \
  --use-per-device 80 \
  --sparse-kv-outer-fused-state \
  --output runs/mini4_sandwich_fused_state_kv_outer_16385_20260621.json
```

Then expand to:

```text
8193, 32769
```

Expected:

- `16385`: exact-match HF and match `hybrid` SHA.
- `8193`/`32769`: match `hybrid` SHA, even though both mismatch HF at step 0.

### 3. Warmed mini profiling

Run:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/profile_minimax_m3_hybrid_kv_outer.py \
  --seq-len 32769 --modes hybrid,hybrid_kv_outer --profile-layer all --warmups 1 --use-per-device 80 \
  --sparse-kv-outer-fused-state \
  --output runs/mini4_sandwich_profile_fused_state_kv_outer_32769_20260621.json
```

Compare against previous baselines:

```text
hybrid warmed total:                  ~32867 tok/s in direct fused session
old two-kernel hybrid_kv_outer:        ~32686 tok/s from earlier post-block_d profile
current direct fused hybrid_kv_outer:  ~32118 tok/s
```

Do not call it successful unless generation correctness is also logged.

### 4. Full model only after mini correctness

Default full quant target:

```text
/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090
```

Only run full model after mini generation correctness is stable.

## Important pitfalls

1. **No atomics needed if slot-serial.** Do not try to update shared online-softmax state for all slots in one launch.
2. **Duplicate top-k semantics matter.** Runtime default is no dedupe. Duplicate blocks across slots must contribute duplicate mass.
3. **Causal mask is `< visible_len`, not `<=`.**
4. **Top-k indexing must preserve current behavior:**

```python
index_head = min(kv_head, topk.shape[0] - 1)
```

5. **Batch indexing:** use flattened `query_global = batch * q_len + query_offset`.
6. **Paged cache update must still happen** before sparse attention.
7. **Profile warm.** Cold timings are misleading.
8. **Keep all existing paths.** The new fused-state path must be gated and must not change default behavior.
9. **Log every run in `experiment_result.md`.**
10. **Commit completed validated changes.**

## Success criteria

Minimum useful result:

- New fused-state path is gated, default behavior unchanged.
- Unit tests pass.
- Fused-state output matches old two-kernel KV-outer on a focused duplicate-topk test.
- Sandwich mini generation at `16385` matches `hybrid` and HF exactly.
- Sandwich mini generation at `32769` matches `hybrid` generated SHA.
- Profile prints clear fused-state timing lines.

Good result:

- Warmed 32k mini fused-state is faster than direct fused and comparable to or faster than two-kernel KV-outer.
- Large `partial_out` / `partial_lse` workspaces are absent in fused-state path.

Excellent result:

- Full model warmed long-context profile improves prefill speed without generation degradation.
