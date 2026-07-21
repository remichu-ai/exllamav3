# MiniMax-M3 ExLlamaV3 — Sparse Decode Optimization Handover

## Purpose

This project optimizes MiniMax-M3 ExLlamaV3 sparse-attention decode throughput.  
**Goal:** make forced spare-attn decode competitive with dense/hybrid (41 tok/s → target 30+ tok/s).

## Current recommendations (2026-06-21)

- **Best forced-sparse decode:** `--index-score-backend parallel_blocks` → 22.0 tok/s, 276ms indexer phase.
- **Best real decode (not forced sparse):** `--modes hybrid` (sparse prefill, dense decode) → 40-41 tok/s.
- **Topk reuse (Proposal 3):** `--topk-refresh-interval 4` saves 32% indexer time, +8% decode throughput, identical tokens.
- **Always set:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, verify GPU is RTX PRO 6000 Blackwell in logs.

## Experiment history (key entries)

| order | what | commit | result |
|---|---|---|---|
| 1 | Wired `parallel_blocks` Triton scorer into decode path | `ca15f84` | 22.0 tok/s decode (up from 15.0). Indexer 276ms (down from 1025ms). |
| 2 | Proposal 1: fused decode score+topk Triton kernel | `adc9712` | **Correct but slower** (15.7 tok/s, 878ms indexer). 1D grid serializes K-cache loads; `parallel_blocks` 3D grid wins. |
| 3 | (this session) | — | Decided: keep `parallel_blocks` as default. Next: Proposal 3. |

## Proposals status

| # | Idea | Status |
|---|---|---|
| 1 | Fused decode score+topk Triton kernel | ✅ Attempted — correct, but slower than parallel_blocks. Kept for reference. |
| 2 | Wire `parallel_blocks` scorer into decode | ✅ Done — 22.0 tok/s baseline. |
| 3 | Top-k reuse across decode tokens (skip indexer N steps) | ✅ Done — 23.7 tok/s at interval 4, 25.0 tok/s at interval 8. Identical tokens. |
| 4 | Sparse prefill + dense decode (essentially hybrid) | Stable fallback at 41 tok/s. |
| 5 | Paper min-heap topk (warp-level heap + shuffle merge) | ❌ Not worth it — modest constant-factor on topk portion (~20% of indexer). |
| 6 | vLLM split-K decode (cudagraph-safe grid) | ❌ Not worth it — 0% throughput gain, cudagraph safety only. |
| 7 | vLLM PDL (score/topk overlap on SM9+) | ❌ Not worth it — serving latency only, negligible throughput. |
| 8 | **Fuse indexer Q projection into attention QKV** | **NEXT** — eliminate separate index-Q matmul per decode step. |
| 9 | Auto-set `--topk-refresh-interval 4` as default | Low-priority — already measured, just a default change. |
| 10 | Sparse prefill + dense decode as default (hybrid) | Planned after Proposal 8 — 2× speedup to 41 tok/s. |

## Next Session Task — Proposal 8 (fused QKV + index-Q matmul)

**Goal:** Fuse `project_index_qk` into `project_qkv` so the index Q is produced
from the same matmul as the main Q/K/V, eliminating a separate matmul launch +
memory roundtrip per layer per decode step. Expected saving: ~5% of per-layer
decode time (one fewer matmul out of ~15 operations).

**Why before Proposal 10 (hybrid):** Proposal 8 is a much smaller code change —
it touches only the matmul dispatch in `project_qkv` / `project_index_qk` — with
low correctness risk (matmul is exact). It can be knocked out quickly and stacked
with the eventual Proposal 10 hybrid default.

**Context from GPU parallelism analysis:** The index Q projection and main QKV
projection both read from the same hidden states `x` and are data-independent
until the sparse attention merge. Currently they run as two separate matmuls.
They can't usefully overlap on GPU streams (both saturate all SMs), but fusing
into one matmul eliminates the redundant launch entirely.

### Implementation sketch

1. In `attn.py`, modify `project_qkv` to optionally also produce the index Q
   (and index K if also fused). The combined weight could be a concatenation
   of W_qkv and W_idx_q (and optionally W_idx_k).
2. Alternative simpler approach: just call `project_qkv` first, then extract
   the index Q heads from the main Q output (if the main Q already includes
   index-indexable dimensions). Check if MiniMax-M3's index heads are a subset
   of Q heads or independent.
3. In `project_minimax_m3_index_qk`, detect if index Q was already produced
   by the fused projection and skip the separate matmul.
4. Benchmark index/triton modes to verify no throughput regression and
   identical tokens.

### Quick-start command

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --model-dir /mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090 \
  --cache-size 20480 --min-prompt-tokens-list 16384 --decode-tokens 32 \
  --modes index --reserve-per-device 4,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 1 --repeats 1 \
  --index-score-backend parallel_blocks --decode-indexer-backend triton \
  --decode-profile --topk-refresh-interval 4
```

### Test after changes

```bash
# Unit tests
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. \
  conda run -n exl_minimax python -m pytest tests/test_minimax_m3_indexer.py -q -v
```

## Success criteria for next handoff

- [ ] Proposal 8 implemented: index Q produced from main QKV matmul (or proven impossible)
- [ ] Benchmark shows measurable throughput improvement (~5% target)
- [ ] Unit tests pass
- [ ] Generated tokens identical to pre-fusion baseline
- [ ] experiment_result.md updated