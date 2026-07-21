# MiniMax-M3 KV-Outer Fused Prefill Handover

Date: 2026-06-21

This handover is for the next session to implement a fused replacement for the current experimental MiniMax-M3 `hybrid_kv_outer` sparse prefill path.

## TL;DR

Current `hybrid_kv_outer` is correct relative to `hybrid` on the minimodel at aligned long contexts, but the current implementation is still a two-stage partial+merge design:

1. Build reverse index / KV-block tiles.
2. Partial kernel computes local softmax output per selected KV block and writes huge `partial_out` + `partial_lse` workspaces.
3. Merge kernel combines the partials by LSE weighting and writes final output.

Warmed profiling shows the two-kernel sparse-layer time is now very close to `hybrid`, but the main remaining optimization target is still to avoid `partial_out` and `partial_lse` traffic.

Recommended next step: add a **gated fused path** that computes final sparse attention output directly with online softmax, validate against the existing two-kernel `hybrid_kv_outer` path on the mini model, and only then benchmark on the full model.

Do **not** remove the existing two-kernel path. Keep it as fallback/reference.

## Current git state to start from

Recent relevant commits:

```text
61bb019 Tune kv outer merge tile default
a5d7175 Profile hybrid kv outer long context
54eb852 Log long context hybrid kv outer comparison
e7d33ca Log hybrid kv outer mini comparisons
```

Important current default change from `61bb019`:

```python
# exllamav3/modules/minimax_m3_sparse_attn.py
if block_d is None:
    block_d = head_dim if head_dim <= 128 else 64
```

This made MiniMax-M3 `head_dim=128` use full-D merge tiles by default. It is correct but only modestly helpful.

## Required run environment

Always use:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Verify logs show:

```text
NVIDIA RTX PRO 6000 Blackwell Workstation Edition
```

Use the conda env:

```bash
/home/remichu/miniconda3/envs/exl_minimax/bin/python
```

## Golden correctness targets

Primary mini-model correctness target:

```text
Model:     /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich
Reference: tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json
```

The fixture has `max_new_tokens=4`.

Use aligned input lengths to force `hybrid_kv_outer` to dispatch the KV-outer prefill path:

```text
input seq_len 8193  -> prefill 8192
input seq_len 16385 -> prefill 16384
input seq_len 32769 -> prefill 32768
```

Why aligned: runtime only uses KV-outer when `seqlen % sparse_block_size == 0`. Tail/non-aligned chunks fall back to the Q-outer path.

## Current implementation map

Main file:

```text
exllamav3/modules/minimax_m3_sparse_attn.py
```

Key symbols:

```text
_minimax_m3_sparse_prefill_kv_outer_partial_kernel     around line 726
_minimax_m3_sparse_prefill_kv_outer_merge_kernel       around line 824
_minimax_m3_build_kv_outer_tiles                       around line 1289
minimax_m3_sparse_attention_prefill_kv_outer_triton    around line 1356
```

Runtime dispatch:

```text
exllamav3/modules/attn.py
```

Relevant dispatch block:

```python
if sparse_mode == "hybrid_kv_outer" and seqlen % self.minimax_m3_sparse_block_size == 0:
    o = minimax_m3_sparse_attention_prefill_kv_outer_triton(...)
else:
    o = minimax_m3_sparse_attention_prefill_triton(...)  # stable Q-outer hybrid path
```

Note: decode remains effectively the same as `hybrid`; hybrid modes do not run sparse prefill code for `seqlen == 1`.

## Current two-kernel KV-outer flow

Inside `minimax_m3_sparse_attention_prefill_kv_outer_triton(...)`:

1. Update paged K/V cache:

```python
_update_paged_kv_cache(k_cache, v_cache, k, v, block_table, cache_seqlens)
```

2. Allocate output and workspaces:

```python
out = torch.empty_like(q)
partial_out_workspace = torch.empty((topk_blocks, total_q, group_size, head_dim), dtype=q.dtype, device=q.device)
partial_lse_workspace = torch.empty((topk_blocks, total_q, group_size), dtype=torch.float32, device=q.device)
```

For MiniMax-M3 full-size dimensions and chunk 4096, `partial_out` can be very large. For the mini 32k test it is still substantial.

3. For each KV head:

```python
tiles = _minimax_m3_build_kv_outer_tiles(topk[index_head], batch, query_len, max_sparse_blocks, block_q, deduplicate_blocks)
```

`tiles` contains:

```text
tile_keys, tile_starts, row_offsets, sorted_queries, sorted_slots
```

4. Partial kernel grid is one program per KV-block tile:

```python
_minimax_m3_sparse_prefill_kv_outer_partial_kernel[(tile_keys.numel(),)](...)
```

It computes local attention over one sparse block for up to `BLOCK_Q` queries that selected that block and writes:

```text
partial_out[slot, query, h, d]
partial_lse[slot, query, h]
```

5. Merge kernel grid:

```python
merge_grid = (total_q, triton.cdiv(head_dim, block_d))
_minimax_m3_sparse_prefill_kv_outer_merge_kernel[merge_grid](...)
```

It loads all `topk_blocks` partials for each query/head, LSE-merges them, and writes final `out`.

## Profiling evidence

The profiling harness added in `a5d7175`:

```text
util/profile_minimax_m3_hybrid_kv_outer.py
```

It supports:

```text
--profile-layer all
--sparse-kv-outer-block-q <int>
--sparse-kv-outer-block-d <int>
```

### Warmed total prefill, old default before block_d tuning

From `experiment_result.md`:

| prefill tokens | `hybrid` tok/s | `hybrid_kv_outer` tok/s | warmed gap |
|---:|---:|---:|---:|
| 8192 | 49994.890 | 48383.431 | KV-outer 3.2% slower |
| 16384 | 41348.000 | 40915.652 | KV-outer 1.0% slower |
| 32768 | 33100.180 | 32939.430 | KV-outer 0.5% slower |

This means cold benchmark numbers were misleading; always warm up.

### Sparse layer profile at 32768 prefill, old default

| mode | layer time |
|---|---:|
| `hybrid` Q-outer | ~24.1–24.2 ms |
| `hybrid_kv_outer` total | ~24.6–24.7 ms |

KV-outer breakdown per sparse layer at 32768 prefill:

| part | time |
|---|---:|
| builder | ~2.7 ms |
| partial kernel | ~14.8 ms |
| merge kernel | ~6.7 ms |
| total | ~24.6 ms |

### Post block_d=128 default profile

After `61bb019`, 32768 warmed profile:

| mode | prefill tok/s | sparse layer profile |
|---|---:|---|
| `hybrid` | 32765.250 | Q-outer `23.940 ms`, `24.392 ms` |
| `hybrid_kv_outer` | 32686.419 | KV-outer `23.713 ms`, `24.090 ms` |

KV-outer is essentially tied with Q-outer on mini, but the partial+merge design is still the biggest remaining optimization opportunity.

## Important correctness findings

Current `hybrid_kv_outer` matches `hybrid` token-for-token on sandwich mini-model aligned contexts:

- 8192 prefill: same generated SHA as `hybrid`; both mismatch HF at step 0.
- 16384 prefill: both exact-match HF.
- 32768 prefill: same generated SHA as `hybrid`; both mismatch HF at step 0.

The HF mismatches at 8k/32k are shared by `hybrid` and `hybrid_kv_outer`, so they are **not KV-outer-specific**.

After block_d default tuning:

- 16384 prefill: `hybrid_kv_outer` still exact-match HF and `hybrid`.
- 32768 prefill: `hybrid_kv_outer` still matches `hybrid` exactly and shares the same HF mismatch.

## Recommended fused path design

### Keep it gated

Do not replace current `hybrid_kv_outer` immediately. Add a gate such as one of these:

Option A, parameter gate inside existing mode:

```python
params["minimax_m3_sparse_kv_outer_fused"] = True
```

Option B, new sparse mode alias:

```text
hybrid_kv_outer_fused
kv_outer_fused
```

Option A is more surgical and avoids changing mode parsing everywhere. Option B is easier to call from scripts. If using Option B, update:

```text
exllamav3/generator/minimax_m3_env.py
exllamav3/modules/attn.py mode parser
bench_minimax_m3_sparse_attention.py mode list
util/compare_minimax_m3_exl3_hf_reference.py mode list
```

Recommended for first implementation: **Option A**. Add an optional boolean param and a CLI arg only in test/profile scripts first.

### Function shape

Add a new lower-level function, leaving the old one intact:

```python
@torch.no_grad()
def minimax_m3_sparse_attention_prefill_kv_outer_fused_triton(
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
    block_q: int = 1,  # see below
    block_d: int | None = None,
    profile: bool = False,
) -> torch.Tensor:
    ...
```

Then in `minimax_m3_sparse_attention_prefill_kv_outer_triton(...)` or the caller dispatch:

```python
if params.get("minimax_m3_sparse_kv_outer_fused", False):
    o = minimax_m3_sparse_attention_prefill_kv_outer_fused_triton(...)
else:
    o = minimax_m3_sparse_attention_prefill_kv_outer_triton(...)
```

### Practical first fused kernel: per-query direct online softmax

The safest first fused kernel is **one Triton program per `(query_global, kv_head)`**, computing all `group_size` Q-heads and full `head_dim` for that query/KV-head.

This is not a true reverse-index KV-reuse kernel, but it is the simplest correct way to fuse partial+merge and eliminate the huge workspaces. It also bypasses the builder entirely.

Grid:

```text
(total_q, num_kv_heads)
```

Within each program:

```text
query_global = tl.program_id(0)
kv_head = tl.program_id(1)
batch = query_global // q_len
query_offset = query_global - batch * q_len
visible_len = cache_seqlens[batch] + query_offset + 1
first_q_head = kv_head * group_size

Load q[group_size, head_dim]
Initialize m[group_size] = -inf
Initialize l[group_size] = 0
Initialize acc[group_size, head_dim] = 0

for slot in range(topk_blocks):
    sparse_block = topk[index_head, query_global, slot]
    block_start = sparse_block * sparse_block_size
    token_pos = block_start + arange(0, sparse_block_size)
    page = block_start // PAGE_SIZE
    page_off = block_start % PAGE_SIZE
    phys = block_table[batch, page]

    Load K[head_dim, sparse_block_size]
    scores[group_size, sparse_block_size] = q @ K * sm_scale
    mask token_pos < visible_len and sparse_block valid

    # online softmax update over this selected block
    block_m = max(scores, axis=1)
    p = exp2(scores - block_m)
    block_l = sum(p, axis=1)
    block_acc = p @ V

    new_m = max(m, block_m)
    alpha = exp2(m - new_m)
    beta = exp2(block_m - new_m)
    new_l = l * alpha + block_l * beta
    acc = acc * (l * alpha / new_l) + block_acc * (beta / new_l)
    m = new_m
    l = new_l

Store acc[group_size, head_dim] to out
```

Important: the current kernels use base-2 exponentials with `scale * 1.4426950408889634`. Match that exactly.

Current partial kernel lines 795-815 show the local softmax math:

```python
scores = tl.dot(q_rows, k_tile) * (scale * 1.4426950408889634)
m = tl.max(scores, axis=1)
p = tl.exp2(scores - m[:, None])
denom = tl.sum(p, axis=1)
lse = m + tl.log2(denom)
acc = tl.dot(p.to(v_tile.dtype), v_tile)
acc = acc / denom[:, None]
```

Current merge kernel lines 849-860 show LSE weighting:

```python
lse_max = tl.max(lse, axis=0)
weights = tl.exp2(lse - lse_max)
weights = weights / sum(weights)
merged = sum(partial * weights)
```

The fused online update must be algebraically equivalent to partial local softmax + LSE merge. A simpler first version may store unnormalized `acc_sum` and `l` until the end:

```text
acc_sum = acc_sum * alpha + block_acc_sum * beta
l = l * alpha + block_l * beta
final = acc_sum / l
```

Where `block_acc_sum = p @ V` is unnormalized. This is less error-prone than repeatedly maintaining normalized `acc`.

### Preserve duplicate-block semantics

Current runtime passes:

```python
deduplicate_blocks = params.get("minimax_m3_sparse_kv_outer_deduplicate", False)
```

So default runtime behavior is `deduplicate_blocks=False`.

The fused direct-topk kernel must loop over top-k slots exactly as stored. Do not deduplicate duplicate sparse block IDs unless a param explicitly requests it. Duplicate selected blocks should contribute duplicate mass, matching current `hybrid`/`hybrid_kv_outer` behavior.

### Top-k indexing

Current code uses:

```python
index_head = min(kv_head, topk.shape[0] - 1)
topk[index_head]
```

Preserve this behavior.

Topk per head is currently shaped like:

```text
topk[index_head, total_q, topk_blocks]
```

For batch > 1, `query_global = batch * q_len + query_offset`; use this flattened index.

### Causal mask

For prefill, current visible length per query is:

```python
visible_len = prefix_len + query_offset + 1
```

A token in a selected sparse block is visible if:

```python
token_pos < visible_len
```

Do not use `<=`.

### Paged K/V cache addressing

Use the same addressing as current partial kernel:

```python
block_start = sparse_block * sparse_block_size
token_pos = block_start + offs_n
page = block_start // page_size
page_off = block_start - page * page_size
phys = tl.load(block_table + batch * num_pages_per_seq + page)

k_ptrs = k_cache + (((phys * page_size + page_off + offs_n[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
v_ptrs = v_cache + (((phys * page_size + page_off + offs_n[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
```

### Kernel dimensions for first attempt

Use MiniMax-M3 constants:

```text
group_size = 16
head_dim = 128
sparse_block_size = 128
topk_blocks = 16
```

Recommended first kernel constexprs:

```text
BLOCK_H = next_power_of_2(group_size)  # 16
BLOCK_D = head_dim                    # 128 for MiniMax-M3
BLOCK_N = sparse_block_size           # 128
```

This program will hold:

```text
q_tile:    [16, 128]
scores:    [16, 128]
acc_sum:   [16, 128]
v_tile:    [128, 128]
k_tile:    [128, 128]
```

This is heavy but manageable for correctness. If register pressure is too high, fall back to `BLOCK_D=64` and use a D-split grid with shared `m/l` problem. Avoid D-split at first because online softmax state must be consistent across D. Full-D is simpler and was already safe for merge.

If full-D per-query kernel is too slow, it is still useful as a correctness reference for a later more advanced fused kernel.

## More advanced true KV-outer fusion options

The direct per-query fused kernel avoids builder and workspaces, but it does not preserve KV-block reuse. If performance is not good, consider these later:

### Option 1: fused partial accumulation with state buffers

Keep reverse-index tiles, but write only compact per-query state:

```text
m[total_q, group_size]
l[total_q, group_size]
acc[total_q, group_size, head_dim]
```

Each KV tile updates `m/l/acc`. This requires safe cross-program reductions for multiple tiles updating the same query. Atomics for online softmax state are hard and likely not worth it unless carefully staged.

### Option 2: query-group fused kernel using topk directly

One program handles a small `BLOCK_Q` group of contiguous queries, each looping its topk slots. This improves occupancy and q reuse but still does not reuse K by hot KV block. It is probably the next practical step after per-query.

### Option 3: two-level reduction but smaller workspace

Instead of `partial_out[topk_blocks, total_q, group_size, head_dim]`, write reduced unnormalized accumulators with smaller grouping or use fp16/fp32 carefully. This still has workspace but may reduce traffic.

## Implementation plan

### Step 1 — Add fused kernel and function behind a gate

Add to `exllamav3/modules/minimax_m3_sparse_attn.py`:

```text
_minimax_m3_sparse_prefill_kv_outer_fused_query_kernel
minimax_m3_sparse_attention_prefill_kv_outer_fused_triton
```

Keep code style consistent: no semicolons, match existing Triton conventions.

Add profiling print, e.g.:

```text
KV_OUTER_FUSED_PROFILE layer ... cache_update_ms ... fused_ms ... total_ms ...
```

### Step 2 — Wire gated runtime dispatch

In `exllamav3/modules/attn.py`, inside the existing `hybrid_kv_outer` branch, dispatch fused only if:

```python
params.get("minimax_m3_sparse_kv_outer_fused", False)
```

Fallback to existing `minimax_m3_sparse_attention_prefill_kv_outer_triton` otherwise.

Also extend relevant scripts to pass the param:

```text
util/profile_minimax_m3_hybrid_kv_outer.py
util/compare_minimax_m3_exl3_hf_reference.py  # optional, only if you want CLI-driven generation checks
bench_minimax_m3_sparse_attention.py          # optional later
```

For first validation, it is enough to add the flag to the profiling harness or a small new util script.

### Step 3 — Unit/lower-level correctness

Prefer adding focused tests before full generation:

```text
tests/test_minimax_m3_sparse_attn.py
```

Suggested tests:

1. Random small q/k/v/cache/topk, compare fused output vs existing two-kernel `minimax_m3_sparse_attention_prefill_kv_outer_triton`.
2. Include duplicate topk blocks.
3. Include nonzero `cache_seqlens` if feasible.
4. Include odd query length only if the function is called directly; runtime path only dispatches aligned chunks.

Run:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
/home/remichu/miniconda3/envs/exl_minimax/bin/python -m pytest \
  tests/test_minimax_m3_sparse_attn.py tests/test_minimax_m3_runtime_toggles.py -q
```

Current baseline result before fused work: `29 passed`.

### Step 4 — Mini generation correctness

Use sandwich fixture. Start at 16385 because current `hybrid` and `hybrid_kv_outer` exact-match HF there:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 16385 \
  --modes hybrid,hybrid_kv_outer \
  --use-per-device 80 \
  --output runs/<name>.json
```

If using a param gate rather than a new mode, you will need to add a CLI arg such as:

```text
--sparse-kv-outer-fused
```

to the compare script, and pass:

```python
params["minimax_m3_sparse_kv_outer_fused"] = True
```

Then expand:

```text
8193,16385,32769
```

Interpretation:

- At 16385, fused should exact-match HF and `hybrid`.
- At 8193/32769, fused should match `hybrid`/old `hybrid_kv_outer` generated SHA even if both mismatch HF.

### Step 5 — Warmed mini profiling

Use the profiling harness with warmup:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/profile_minimax_m3_hybrid_kv_outer.py \
  --seq-len 32769 --modes hybrid,hybrid_kv_outer --profile-layer all --warmups 1 --use-per-device 80 \
  --output runs/<profile-name>.json
```

Again, add/pass `--sparse-kv-outer-fused` if using a param gate.

Compare to current post-change baseline:

```text
hybrid total:          ~32765 tok/s
hybrid_kv_outer total: ~32686 tok/s
Q-outer sparse layer:  ~23.94 / 24.39 ms
KV-outer sparse layer: ~23.71 / 24.09 ms
```

If the first per-query fused kernel is slower, that is not necessarily failure; it may still be a useful correctness reference. The real win requires either preserving KV reuse or reducing huge memory traffic enough to offset lost reuse.

### Step 6 — Only then profile full model

Use full model only after mini correctness is stable:

```text
/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090
```

Required env still includes:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Record layer split / visible GPUs / cache size / prefill chunk size in `experiment_result.md`.

## Commands/results already run

### Long-context correctness comparison before fused work

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/compare_minimax_m3_exl3_hf_reference.py \
  --model-dir /mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich \
  --reference tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json \
  --seq-lens 8193 \
  --modes hybrid,hybrid_kv_outer \
  --use-per-device 80 \
  --output runs/mini4_sandwich_hybrid_vs_kv_outer_8193_20260621.json
```

Similar commands were run for `16385` and `32769`.

Results:

| prefill tokens | mode | prefill tok/s | decode tok/s | vs HF fixture | vs hybrid |
|---:|---|---:|---:|---|---|
| 8192 | `hybrid` | 7208.139 | 153.203 | mismatch at step 0; 0/4 top-1 | baseline |
| 8192 | `hybrid_kv_outer` | 2929.832 | 389.861 | same mismatch as hybrid; 0/4 top-1 | identical generated SHA |
| 16384 | `hybrid` | 11595.127 | 148.617 | exact match; 4/4 top-1 | baseline |
| 16384 | `hybrid_kv_outer` | 5251.174 | 346.551 | exact match; 4/4 top-1 | identical generated SHA |
| 32768 | `hybrid` | 14140.421 | 142.291 | mismatch at step 0; 0/4 top-1 | baseline |
| 32768 | `hybrid_kv_outer` | 8969.257 | 368.830 | same mismatch as hybrid; 0/4 top-1 | identical generated SHA |

These numbers include cold overhead; use warmed profile for speed conclusions.

### Warmed profile commands

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/remichu/miniconda3/envs/exl_minimax/bin/python util/profile_minimax_m3_hybrid_kv_outer.py \
  --seq-len 32769 --modes hybrid,hybrid_kv_outer --profile-layer all --warmups 1 --use-per-device 80 \
  --output runs/mini4_sandwich_profile_hybrid_vs_kv_outer_bddefault128_32769_20260621.json
```

Post-change result:

```text
PROFILE_TOTAL {"mode": "hybrid", "prefill_tokens": 32768, "prefill_s": 1.000084, "prefill_tok_s": 32765.25}
PROFILE_TOTAL {"mode": "hybrid_kv_outer", "prefill_tokens": 32768, "prefill_s": 1.002496, "prefill_tok_s": 32686.419}
```

KV-outer per sparse layer:

```text
layer 2: build_ms 2.385 partial_ms 14.908 merge_ms 6.112 total_ms 23.713
layer 3: build_ms 2.489 partial_ms 15.143 merge_ms 6.157 total_ms 24.090
```

## Known pitfalls

1. **Do not trust cold timings.** First KV-outer warmup can show builder times around `35-40 ms` because of cold PyTorch/Triton overhead.
2. **Do not report speed success without generation correctness.** Token-identical to `hybrid` is the minimum; exact HF only expected at some fixture lengths.
3. **Preserve duplicate topk semantics.** Runtime default is no dedupe.
4. **Aligned prefill matters.** `hybrid_kv_outer` only dispatches for aligned chunks.
5. **Batch > 1 indexing.** Use flattened `query_global = batch * q_len + query_offset`; do not assume batch 1 inside kernel.
6. **Paged cache update must still happen.** The fused function must update K/V cache before attention, like the current function.
7. **Full-D kernel may hit register pressure.** Start with correctness. If too slow, profile before optimizing.
8. **No semicolons in Python/TS style.** Follow repo style.
9. **Experiment logging is mandatory.** Every test/benchmark must be added to `experiment_result.md` with env, model, command, tokens, cache, throughput, correctness, and conclusion.
10. **Commit completed validated changes.** This repo expects incremental commits.

## Success criteria for the next session

Minimum useful result:

- Fused path is gated and does not change default behavior.
- Unit tests pass.
- Fused output matches old `hybrid_kv_outer` on a focused test with duplicate topk blocks.
- Sandwich mini generation at 16385 matches `hybrid` and HF exactly.
- Sandwich mini generation at 32769 matches `hybrid` generated SHA.
- Profile prints a clear `KV_OUTER_FUSED_PROFILE` line.

Good result:

- Fused path has comparable or better warmed 32k mini profile than two-kernel KV-outer.
- No large `partial_out` workspace allocation in fused path.

Excellent result:

- Full model warmed profile shows prefill improvement at long context without generation degradation.

## Where to record results

Update:

```text
experiment_result.md
```

Add all generated run JSON files under:

```text
runs/
```

Use descriptive names, for example:

```text
runs/mini4_sandwich_fused_kv_outer_16385_20260621.json
runs/mini4_sandwich_profile_fused_kv_outer_32769_20260621.json
```
