# HANDOVER — Fused QKV projection + flash attention for single-token decode

## Implementation status

| Option | Description | Status | Gain |
|---|---|---|---|
| **B** | Python-level fusion — project_qkv + attn_dispatch in one method | ✅ **Done** (2026-06-21) | **0%** — same CUDA kernels, just code restructuring |
| **C** | Custom CUDA kernel — Q stays in registers across matmul→attention | ❌ **Not started** | **1–3%** (only real path to savings) |
| A | Modify flash_attn internals | ❌ Abandoned (fragile) | — |

**Key finding from Option B implementation:** the Python-level restructuring is correct (verified identical tokens at 1024/1025/2048/4096 tokens) but provides zero speedup. All CUDA kernel launches are unchanged. **Only Option C can deliver measurable gain.**

The Option B code is committed and serves as the scaffolding for Option C — the `fused_qkv_decode_flash_attn` method is the single target to replace with a CUDA kernel. See `experiment_result.md` 2026-06-21 entry for full test details.

## Goal

Fuse the per-layer `project_qkv` kernel launch into the `flash_attn_with_kvcache` kernel for single-token decode, eliminating one kernel launch, Q tensor VRAM write, and Q tensor VRAM read per layer per decode step.

## Why

The current hybrid decode path does this per layer, per token:

```
[kernel 1] project_qkv: matmul x@W_q → Q, x@W_k → K, x@W_v → V, write all to VRAM
[kernel 2] flash_attn_with_kvcache: read Q, read K, read V, write K/V into page cache, compute attention
```

For seqlen=1, Q is tiny ([1, 32, 128] = 8KB) and K,V are even smaller (GQA: [1, 8, 128] = 2KB each). The matmul cost is negligible. What costs is:
- **Kernel launch overhead**: 63 layers × 38 tok/s ≈ 2400 unnecessary kernel launches per second
- **VRAM round-trip for Q**: write Q (8KB), read Q (8KB) per layer per token — small but wasted bandwidth

The fused kernel would:
```
[kernel 1] fuse: project Q → keep in registers, project K,V → pass to flash_attn which inline-stores to cache
```

## Model configuration (MiniMax-M3)

From the quant at `/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090`:

- Layers: 63 (plus embedding + LM head)
- Hidden dim: 4096
- Q heads: 32
- KV heads: 8 (GQA, 4 Q heads per KV head)
- Head dim: 128
- QKV total dim: (32 + 8 + 8) * 128 = 6144
- MoE: yes (MLP layers are MoE-routed)
- Sparse attention: MiniMax-M3 specific, but **not used during hybrid decode** (hybrid decode is dense)

## Current code path — exact locations

### Entry: `exllamav3/modules/attn.py`

| step | location | what |
|---|---|---|
| 1 | line 505 | `attn_mode = params.get("attn_mode", "flash_attn_nc")` — hybrid uses `"flash_attn"` |
| 2 | line 507–508 | `case "flash_attn": x = self.decode_flash_attn(x, bsz, seqlen, params)` |
| 3 | line 1275 | `def decode_flash_attn(...)` — the main decode path |
| 4 | line 1296 | `q, k, v, g = self.project_qkv(x, params)` ← **KERNEL 1** |
| 5 | line 1232–1253 | Q/K norms, RoPE (may fuse into project_qkv depending on config) |
| 6 | line 1329–1358 | MiniMax-M3 indexer check — **skipped for hybrid decode** (q_len==1, dense path) |
| 7 | line 1360–1489 | MiniMax-M3 sparse attention check — **skipped for hybrid decode** |
| 8 | line 1506–1527 | Falls through to `else:` → `attn_dispatch(q, k, v, cache=..., ...)` ← **KERNEL 2** |

### `project_qkv` (line 519–608)

Three separate quantized matmuls for seqlen==1:

```python
# line 533–558: Q projection via multi_qg (fused Q + gate for seqlen==1)
if bsz * q_len == 1:
    qgh = self.prealloc_qgh_1   # scratch buffer
    qg = self.prealloc_qg_1     # scratch buffer
ext.exl3_mgemm(x, self.multi_qg.ptrs_trellis, qg, ...)
q = qg[0].view(bsz, q_len, num_q_heads * head_dim)
g = qg[1].view(bsz, q_len, num_q_heads * head_dim)

# line 560–590: K,V projection via multi_kv
if bsz * q_len == 1:
    kvh = self.prealloc_kvh_1   # scratch buffer
    kv = self.prealloc_kv_1     # scratch buffer
ext.exl3_mgemm(x, self.multi_kv.ptrs_trellis, kv, ...)
k = kv[0].view(bsz, q_len, num_kv_heads * head_dim)
v = kv[1].view(bsz, q_len, num_kv_heads * head_dim)
```

Uses `ext.exl3_mgemm` — the ExLlamaV3 quantized matmul C extension. For 3bpw, this is a packed-int matmul with unpacking.

### `attn_dispatch` → `flash_attn_with_kvcache` (dispatch.py line 52, flash_attn_2.py line 5)

```python
# dispatch.py line 52
def attn_dispatch(q, k, v, cache, block_table, cache_seqlens, ...):
    # Build AttnArgs, get k_cache/v_cache tensors from cache
    # Try registered backends in order:
    #   fn_flash_attn_with_kvcache → fn_flash_attn_func → fn_flash_attn_varlen_func → ...

# flash_attn_2.py line 14 - fn_flash_attn_with_kvcache
return flash_attn_with_kvcache(
    q = args.q,          # [1, 1, 32, 128] — read from VRAM
    k = args.k,          # [1, 1, 8, 128]
    v = args.v,          # [1, 1, 8, 128]
    k_cache = args.k_cache,   # [pages, page_size, 8, 128] — full KV cache
    v_cache = args.v_cache,
    block_table = args.block_table,
    cache_seqlens = args.cache_seqlens,
    causal = args.causal,
    softmax_scale = args.sm_scale,
    ...
)
```

### `flash_attn_with_kvcache`

This is the upstream `flash_attn` library function (not ExLlama code). It does:
1. Reads K and V (new token) from VRAM
2. Writes K and V into the paged KV cache at the position `[cache_seqlens]` in `block_table`
3. Reads the full K, V cache
4. Computes attention: Q@K^T, softmax, @V
5. Writes output O

### Hybrid decode condition

In `should_run_minimax_m3_indexer` and `should_run_minimax_m3_sparse_attention_triton`, when `mode == "hybrid"` and `seqlen == 1`, both return False. This means hybrid decode falls through to dense `attn_dispatch` — no sparse indexer, no sparse attention. The indexer and sparse paths are only invoked for multi-token prefill.

## Profiling data for context

Non-profiled 16k hybrid benchmark (no CUDA events, real speed):

| component | time per 32 tokens |
|---|---|
| Total decode | 825 ms (38.8 tok/s) |
| No per-component breakdown available without profiling |

Profiled 16k hybrid benchmark (CUDA events per layer, inflated by sync overhead):

| component | time per 32 tokens | per-token (for 63 layers) |
|---|---:|---:|
| model_forward total | 1129 ms | 35.3 ms |
| project_qkv | 151 ms | 4.7 ms |
| dense_decode_attn | 135 ms | 4.2 ms |
| project_o | 87 ms | 2.7 ms |
| attn_norm | 22 ms | 0.7 ms |
| mlp | 429 ms | 13.4 ms |

**Note:** profiling adds ~35% overhead (`825ms → 1129ms`). Real per-token times are about 74% of profiled. Real project_qkv is probably ~3.5ms for 63 layers, or ~55µs per layer per token. The kernel launch overhead is a few µs. So the total saving from fusion is small but cumulative across millions of decode steps.

## Implementation approach

### Option A: Within ExLlama, call flash_attn_with_kvcache with Q from registers (harder)

Modify `decode_flash_attn` to combine project_qkv + attention into a single C extension call. This means writing a new function that:
1. Does the quantized matmul for Q, K, V (reusing `exl3_mgemm`)
2. Writes K, V to cache
3. Computes attention

This requires reaching into flash_attn's internals or reimplementing the attention step. High effort, fragile.

### Option B: Fuse project_qkv + flash_attn_with_kvcache at the Python/CUDA boundary (easier)

Modify the `fn_flash_attn_with_kvcache` wrapper to accept the hidden state `x` and do the QKV projection internally, then pass directly to flash_attn. This means:

1. Write a new function `fn_flash_attn_with_kvcache_fused(args, x, q_proj, k_proj, v_proj)` in `exllamav3/modules/attention_fn/flash_attn_2.py`
2. It calls `exl3_mgemm` for QKV projection, then immediately passes results to `flash_attn_with_kvcache`
3. Add a new case in `attn_dispatch` or in `decode_flash_attn` that calls the fused path for seqlen==1 + dense attention

This avoids modifying flash_attn internals but still eliminates the Q memory round-trip because Q is produced and consumed in the same Python call scope. However, the kernel launches are still separate unless we go to CUDA level.

### Option C: Custom CUDA kernel (**the only path to real gain**)

Option B confirmed: same kernels = same speed. All savings depend on writing a single CUDA kernel that eliminates the Q VRAM round-trip and kernel launch overhead.

Write a CUDA kernel that does:
1. Load hidden state from global memory → registers
2. Load packed Q-weight row, unpack (for 3bpw EXL3 quant), matmul → Q in registers
3. Load packed K-weight row, unpack, matmul → K in registers  
4. Load packed V-weight row, unpack, matmul → V in registers
5. Write K, V to KV cache at correct position
6. Read full K, V cache
7. Compute attention: Q@K^T, softmax, @V
8. Write output

**Challenges:** The matmul path must handle the EXL3 quantized format (3bpw with trellis pointers). The attention path can borrow from flash_attn's implementation. The estimated gain is still only ~1–3% because the bottleneck is the `Q@K_cache^T` over 16k+ cached tokens (unchanged) and the MLP forward (unchanged).

**Target method to replace:** `Attention.fused_qkv_decode_flash_attn()` in `attn.py`.

### Recommendation

Option B is complete — concept validated, zero speedup confirmed. **Proceed directly to Option C** for any real gain, or deprioritize this optimization if the 1–3% isn't worth the CUDA engineering effort. Option A remains unrecommended.

## Expected gain

| what | estimated saving |
|---|---|
| Kernel launch overhead (saved only by Option C) | ~63 launches saved per token, negligible in wall time |
| Q VRAM write + read (saved only by Option C) | ~8KB write, ~8KB read per layer per token |
| Total estimated decode speedup (requires Option C) | **~1–3%** (small but cumulative) | Option B confirmed 0% — gain requires CUDA kernel |

The gain is modest because for seqlen==1, the bottleneck is the `Q@K_cache^T` attention computation over 16k+ cached tokens (which is unchanged) and the MLP forward (which is unchanged). The QKV projection is only ~3.5ms out of ~26ms per token.

## Validation

1. Compare generated tokens: `fused` vs `non-fused` hybrid decode must produce identical tokens for the same prompt
2. Use `bench_minimax_m3_sparse_attention.py --modes hybrid --decode-tokens 32 --min-prompt-tokens-list 16384` with and without the fused path
3. Run at 16k, 32k to confirm no regression

## Relevant files

| file | role |
|---|---|
| `exllamav3/modules/attn.py` | `decode_flash_attn` (line 1275), `project_qkv` (line 519), attention dispatch (line 505) |
| `exllamav3/modules/attention_fn/dispatch.py` | `attn_dispatch` function (line 52) |
| `exllamav3/modules/attention_fn/flash_attn_2.py` | `fn_flash_attn_with_kvcache` wrapper (line 5) |
| `exllamav3/modules/attention_fn/common.py` | `AttnArgs` definition |
| `bench_minimax_m3_sparse_attention.py` | Benchmark script for hybrid mode |
| `exllamav3/cache.py` | `Cache.get_layer()` (line 86, dispatch.py) — KV cache tensor retrieval |
