# MiniMax-M3 sparse attention: llama.cpp PR #24908 vs our ExLlamaV3 implementation

Cross-implementation analysis of the upstream llama.cpp MSA PR
(<https://github.com/ggml-org/llama.cpp/pull/24908>, `Add MiniMax-M3 (MSA) support`,
author `timkhronos`) against our ExLlamaV3 `minimax_m3_sparse_attention` paths,
focused on the `hybrid` mode that is our current stable default.

PR source reviewed from the local clone
`/mnt/nvme2n1/gallama2/minimaxm3/llama.cpp` (branch `pr-24908`). Core file:
`src/models/minimax-m3.cpp`, plus `llama-kv-cache.{h,cpp}`, `llama-hparams.h`,
`gguf-py/gguf/constants.py`, `conversion/minimax.py`.

Logged to `experiment_result.md` under date 2026-06-23.

---

## 1. What the MSA algorithm is (the shared spec both implement)

Per **sparse layer** (= every MoE layer, `il >= n_layer_dense_lead`; for M3 the
first 3 layers are dense), for each query and each GQA group:

1. **Index branch** scores the causal context with a lightweight indexer:
   - `index_q_proj` (4 heads x 128) and `index_k_proj` (1 head x 128)
   - RMSNorm (Gemma `(1+w)`), partial RoPE (first `n_rot` dims)
   - score = `index_q . index_k_cache`, max-pooled per 128-token **block**
   - per-group **top-k = 16** blocks selected; the local block is force-included
   - no `1/sqrt(d)` (order-preserving, irrelevant to top-k)
2. **Main branch** attends only over the tokens in the selected blocks:
   fixed budget `k * B_k = 16 * 128 = 2048` keys per query, **independent of
   context length**. This is why decode attention cost stops scaling with context.

Config (from `/mnt/nvme2n1/gallama2/models/MiniMax-M3-full/config.json`):

| key | value |
|---|---|
| num_hidden_layers | 60 |
| dense lead layers | 3 (`sparse_attention_freq` = `[0,0,0,1,1,...]`) |
| num_attention_heads / num_key_value_heads | 64 / 4 (GQA, 16 q-heads per group) |
| head_dim | 128 |
| sparse_num_index_heads | 4 |
| sparse_index_dim | 128 |
| sparse_block_size | 128 |
| sparse_topk_blocks | 16 |
| sparse_init_block | 0 (no sink) |
| sparse_local_block | 1 |
| rope_theta / partial_rotary | 5e6 / 0.5 |

Both implementations match on this spec.

---

## 2. Headline difference: where sparsity is applied

This is the single most important point.

| Phase | llama.cpp PR #24908 (default) | Our `hybrid` mode (stable default) |
|---|---|---|
| Prefill (`seqlen > 1`) | per-GQA-group **masked** FA over full context (the `build_attn_msa_4way` path) | sparse **gather** (`prefill_triton` / `kv_outer` / `qtile`) |
| Decode (`seqlen == 1`) | **sparse gather** (top-k -> gather 2048 KV -> FA), per-step indexer | **DENSE** full attention (`fused_qkv_decode_flash_attn` / `attn_dispatch`) |

**Implication:** The whole point of MSA is that decode reads only 2048 KV per
query so throughput stays flat as context grows. Our `hybrid` mode runs **dense
at decode**, so it does not get that win; our decode attention cost grows with
context length.

**Evidence in our code:**
- `Attention.minimax_m3_sparse_attention_mode` maps `hybrid` -> `"hybrid"`.
- `Attention.should_run_minimax_m3_sparse_attention_triton` returns
  `sparse_mode.startswith("hybrid") and (seqlen is None or seqlen > 1)` ->
  **False at decode**.
- The fused-dense decode path (`attn.py` ~line 1326) explicitly handles
  "single-token hybrid decode" as dense attention.

**Our true full-MSA equivalent is the `triton` mode** (`should_run_minimax_m3_sparse_attention_triton`
returns `True` unconditionally -> sparse prefill + sparse decode + per-step
indexer). `hybrid` deliberately drops sparse decode, almost certainly because
per-step-indexer + sparse-decode correctness was not yet validated/gated (matches
AGENTS.md treating `hybrid` as stable and sparse-decode variants as experimental).

---

## 3. llama.cpp PR implementation detail (for reference)

Architecture additions:
- New arch `LLM_ARCH_MINIMAX_M3`. Indexer hparams: `indexer_block_size`,
  `indexer_top_k`, `indexer_local_blocks`, `indexer_n_head`, `indexer_head_size`.
- Per sparse layer: `index_q_proj`, `index_k_proj`, `index_q_norm`,
  `index_k_norm` (Gemma `+1` baked into weights **at conversion**).
- **Index key cache `k_idx`:** single head, 128-dim, **F32**, co-allocated on the
  *same backend buffer* as the main K/V cache. (Earlier host-resident version
  caused a full host->device copy every sparse layer every decode step; moved
  to GPU to kill a ~26 ms/token slope at 30k.)

Index branch (the default "decomposed" GPU path):
1. `iq = index_q_proj(cur)` -> `[128, 4, T]`; `ik = index_k_proj(cur)` -> `[128, 1, T]`
2. RMSNorm, partial RoPE
3. `cpy_k_idx` stores `ik` into the index cache
4. **Scoring with stock ops:** `ggml_cont(ik2d) @ iq2d` -> `[n_kv, Hd*S]`;
   `+ causal mask`; **block max-pool** (`ggml_pool_2d MAX`, kernel = block_size)
   -> `bs [nblk, Hd, S]`. The `ggml_cont` before `mul_mat` is **load-bearing**
   (strided cache view falls off the fast path).
5. **Selection** (small custom CPU op `msa_mask_from_scores_4way_op`): per group,
   force local block(s) (`+inf`), `partial_sort` top-k, build a block mask.

Two execution paths:
- `build_attn_msa_decode` (single-token batches): `bs + local_bias` -> `top_k`
  -> expand block idx -> token idx -> **gather** K/V via `get_rows` ->
  `flash_attn_ext`. Fixed 2048 KV/query. **The fast path.**
- `build_attn_msa_4way` (multi-token / prefill): per-group **block mask**
  (non-selected blocks = `-inf`) -> `flash_attn_ext` over full context, run
  **separately per GQA group**. Simpler/auditable, but reads full context 4x;
  the PR admits prefill "is not" as fast as the official implementation.

Requirements/limitations stated by the PR:
- Requires flash attention (calls `ggml_flash_attn_ext` directly, assumes
  non-transposed V). FA off -> dense fallback + one-time warning.
- Single stream only (`-np 1`); block selection anchored to absolute KV slots,
  not validated for left-padding / mixed-sequence layouts.
- Unquantized KV cache only (f16 K/V); quantized cache untested. Indexer key
  cache is f32 regardless of main cache type.
- The legacy `want_shared` monolithic op (amax over heads -> shared mask) is
  marked **incorrect**; default is per-group decomposed.

---

## 4. Our implementation detail

Dispatch lives in `exllamav3/modules/attn.py`; kernels in
`exllamav3/modules/minimax_m3_sparse_attn.py`; indexer reference + Triton in
`minimax_m3_indexer.py` / `minimax_m3_indexer_triton.py`.

Sparse modes (`minimax_m3_sparse_attention_mode`):
- `hybrid` (and aliases `prefill`, `prefill_triton`, `triton_prefill_dense_decode`)
- `hybrid_exact` -- sparse only when topk covers all visible blocks
- `hybrid_kv_outer`, `hybrid_qtile` -- experimental prefill variants
- `triton` -- sparse prefill + sparse decode + per-step indexer (full MSA)
- `ref` -- torch reference (slow, debug)

`hybrid` flow:
- Prefill (`seqlen > 1`): runs indexer (`run_minimax_m3_indexer`) + sparse gather
  attention (`prefill_triton`, or `kv_outer`/`qtile` variants).
- Decode (`seqlen == 1`): dense. The indexer is skipped unless a debug flag
  (`minimax_m3_run_indexer` / `minimax_m3_validate_topk` / `minimax_m3_sparse_debug`)
  forces it.

Indexer (`run_minimax_m3_indexer`):
- `project_minimax_m3_index_qk`: proj + RMSNorm (Gemma `+1` via
  `norm_constant_bias`, applied at runtime) + partial RoPE.
- Index key cache via `get_minimax_m3_index_k_cache`: separate paged GPU
  side-cache `[max_num_tokens // PAGE_SIZE, PAGE_SIZE, index_dim]`, now allocated
  as **f32** (changed 2026-06-23; Q/K are widened after FP16 RoPE).
- Decode indexer backend selected by `minimax_m3_decode_indexer_backend`:
  `torch` (default), `triton`, `triton-fused`.
- Prefill indexer backend: `triton` if available else `torch`.

What we already ship for sparse decode (currently only reached via `triton` mode):
- `minimax_m3_sparse_attention_decode_triton` -- split-K over selected blocks,
  requires `query_len == 1`.
- Decode indexer backends above.

So **the sparse-decode building blocks already exist**; `hybrid` just does not
route decode through them.

---

## 5. Side-by-side differences

| # | Aspect | llama.cpp PR #24908 | Our ExLlamaV3 (`hybrid`) |
|---|---|---|---|
| 1 | **Decode strategy** | sparse gather (flat throughput) | **dense** (scales with ctx) |
| 2 | Prefill strategy | masked FA per GQA group over full ctx (reads ctx 4x) | sparse gather (selected KV only) -- better structure |
| 3 | Index key cache dtype | **f32** | **f32** after 2026-06-23 change |
| 4 | Index cache placement | co-allocated in K/V backend buffer, load-bearing `cont()` before scoring | separate paged GPU side-cache |
| 5 | Execution model | graph-based ggml (scoring = stock ops; only selection is a custom CPU op); single-stream | eager PyTorch + Triton; multi-sequence paged (`cu_seqlens`/`block_table`) |
| 6 | Force priorities | local only (`+inf`) | init=1e30, local=1e29 (both supported) |
| 7 | Gemma `+1` norm | baked at conversion | applied at runtime via `constant_bias` |
| 8 | FA requirement | hard requirement, dense fallback otherwise | we have a flash-attn path but also a non-FA `attn_dispatch` path |

(Items 6-8 are functionally equivalent for M3; items 1-4 are the real gaps.)

---

## 6. Recommendations

Goal stated by the user: **get sparse decode working** (so decode throughput stops
scaling with context), while keeping `hybrid` prefill gather. Ordered from
highest-impact to lowest.

### R0. Plan of attack (verifiable goals)

1. Add a `hybrid_sparse_decode` mode that = `hybrid` prefill + `triton`-style
   sparse decode + per-step indexer. **Verify:** runtime-toggles unit tests pass
   for the new mode (mirror `test_hybrid_runtime_mode_uses_sparse_prefill_and_dense_decode`
   but assert sparse decode at seqlen==1).
2. Validate correctness on the mini4 sandwich golden fixture. **Verify:**
   generated token IDs match the HF reference / current `hybrid` output across
   block-boundary lengths 1024/1025/2048/2049/.../16384/16385.
3. Validate the full 3.0bpw EXL3 model. **Verify:** non-degenerate greedy output
   (no repeated tokens / NULs / repeated newlines) at a long context, per
   AGENTS.md. Record cmd, GPUs, split, token IDs, speed in `experiment_result.md`.
4. Benchmark decode throughput vs context length (4k and 30k prompts).
   **Verify:** decode t/s is roughly flat for sparse decode vs climbing for dense.

### R1. Enable sparse decode (the main ask)

We already have `minimax_m3_sparse_attention_decode_triton` (split-K decode) and
per-step decode indexer backends. The work is **dispatch wiring + correctness
gating**, not new kernels.

Concrete steps:
- In `minimax_m3_sparse_attention_mode`, add e.g. `hybrid_sparse_decode` ->
  `"hybrid_sparse_decode"`.
- In `should_run_minimax_m3_sparse_attention_triton`, make the new mode return
  True at `seqlen == 1` (and keep True for `seqlen > 1` like hybrid prefill).
- In `should_run_minimax_m3_indexer`, make the new mode run the indexer at
  `seqlen == 1` (the per-step indexer is mandatory for sparse decode, since the
  selected block set changes each token).
- In the decode branch of `flash_attn`/`decode_flash_attn_nc`, when the new mode
  is active, call `run_minimax_m3_indexer` then `minimax_m3_sparse_attention_decode_triton`
  instead of the fused dense path. The `triton` mode already does this; reuse
  that code path.
- Default `minimax_m3_decode_indexer_backend` to a Triton backend
  (`triton` / `triton-fused`) for the new mode, because a per-step `torch`
  indexer in Python loops will dominate decode latency at long context. (This is
  exactly the host/CPU-slowdown the llama.cpp PR hit and fixed.)
- Gate it behind correctness (R0 steps 2-3) before flipping the default.

Risks to watch (these are why `hybrid` is currently dense at decode):
- Per-step indexer latency: at long context, scoring all blocks every token can
  outweigh the attention savings. Mitigations: `minimax_m3_sparse_topk_refresh_interval`
  already exists (reuse top-k for N steps); Triton indexer backend; consider
  caching/skipping the indexer when the prefix is unchanged.
- Block-selection drift / correctness: must match HF reference exactly or output
  degrades. Use the mini4 fixture + full 3.0bpw as gates.
- `cont()`-equivalent: our paged gather already produces contiguous selected KV,
  so we do not have the llama.cpp strided-view problem. (We are ahead here.)

### R2. f32 index key cache (implemented 2026-06-23)

The indexer drives block **selection** (a discrete retrieval), so quantization
error there changes which blocks are read -- a discrete loss, unlike a value
projection. The llama.cpp PR keeps the index key cache at f32 for this reason.
At 128-dim / single-head the memory cost is negligible.

- `get_minimax_m3_index_k_cache` now allocates the index cache as f32. Projection,
  RMSNorm, and RoPE still run through the existing FP16 extension path, then Q/K are
  widened to f32 before cache update/scoring.
- **Verify next:** top-k agreement vs the HF golden fixture before/after, and
  generated-token agreement for the mini4 model. Log in `experiment_result.md`.

### R3. Keep the gather prefill (do not copy the masked-FA path)

The llama.cpp 4-way prefill masks FA per GQA group over the full context (reads
the whole context 4x) and the PR admits it is slower than the official impl. Our
gather-based prefill (`prefill_triton` / `kv_outer` / `qtile`) only reads the
selected KV. This is the better structure; do not regress it. Optionally port
the PR's idea of doing the indexer scoring purely with stock/BLAS ops (we partly
already do this) to simplify the Triton scorer.

### R4. Multi-stream / batching correctness (out of scope for first pass)

The llama.cpp PR is explicitly single-stream. Our path already supports
multi-sequence paged batches. When sparse decode is enabled, keep our
multi-sequence semantics but validate that block selection is anchored correctly
per-sequence (we already key selection off `cache_seqlens`/`block_table`, so this
should hold). Defer unless targeting multi-user serving.

---

## 7. Summary

- Algorithmic core: identical between us and the PR.
- The one behaviorally important gap: **the PR is sparse at decode, our `hybrid`
  is dense at decode.** That gap is the difference between flat and
  context-scaling decode throughput.
- We already ship the kernels for sparse decode (`minimax_m3_sparse_attention_decode_triton`)
  and per-step indexer backends; enabling it is dispatch + correctness gating,
  not new kernels. Recommended as a new `hybrid_sparse_decode` mode, gated by the
  mini4 sandwich fixture + full 3.0bpw correctness checks before it becomes a
  default.
- Two cheap wins to borrow from the PR: f32 index key cache, and ensuring the
  per-step decode indexer runs on a Triton backend (not Python/torch) at long
  context.
