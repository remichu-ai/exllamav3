from __future__ import annotations
"""Verify fused prefill indexer runs correctly at all sequence lengths."""

import time

import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.minimax_m3_indexer import (
    SPARSE_BLOCK_SIZE,
    minimax_m3_update_index_k_cache_torch,
)
from exllamav3.modules.minimax_m3_indexer_triton import (
    minimax_m3_index_prefill_fused_triton,
    minimax_m3_index_prefill_triton,
)

SEQ_LENS = [1024, 1025, 2048, 2049, 4096, 4097, 8192, 8193, 16384, 16385]
TOP_K = 32
NUM_INDEX_HEADS = 32
INDEX_DIM = 128
INIT_BLOCKS = 2
LOCAL_BLOCKS = 3


def make_data(seq_len, batch=1):
    total_q = seq_len * batch
    max_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE

    index_q = torch.randn(total_q, NUM_INDEX_HEADS, INDEX_DIM, dtype=torch.float32, device="cuda")
    index_k_cache = torch.randn(max_pages, PAGE_SIZE, INDEX_DIM, dtype=torch.float32, device="cuda")
    index_k = torch.randn(batch, seq_len, INDEX_DIM, dtype=torch.float32, device="cuda")
    block_table = torch.arange(max_pages, dtype=torch.int32, device="cuda").unsqueeze(0)
    cache_seqlens = torch.zeros(batch, dtype=torch.int32, device="cuda")
    minimax_m3_update_index_k_cache_torch(index_k_cache, index_k, block_table, cache_seqlens)

    cu_seqlens_q = torch.arange(0, (batch + 1) * seq_len, seq_len, dtype=torch.int32, device="cuda")
    seq_lens = torch.full((batch,), seq_len, dtype=torch.int32, device="cuda")
    prefix_lens = torch.zeros(batch, dtype=torch.int32, device="cuda")
    return index_q, index_k_cache, block_table, cu_seqlens_q, seq_lens, prefix_lens


def run_one(backend_fn, name, index_q, ik_cache, bt, cu_q, seq_l, pref_l, q_len, max_seq):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        r = backend_fn(
            index_q, ik_cache, bt, cu_q, seq_l, pref_l,
            q_len, max_seq,
            topk=TOP_K, init_blocks=INIT_BLOCKS, local_blocks=LOCAL_BLOCKS,
            sparse_block_size=SPARSE_BLOCK_SIZE,
        )
        torch.cuda.synchronize()
        t = time.perf_counter() - t0
        print(f"  {name:25s} {t:.4f}s  shape={r.shape}")
        return r
    except Exception as e:
        torch.cuda.synchronize()
        t = time.perf_counter() - t0
        print(f"  {name:25s} FAILED after {t:.1f}s: {e}")
        return None


def main():
    for seq_len in SEQ_LENS:
        print(f"\n  seq_len={seq_len}")
        (index_q, ik_cache, bt, cu_q, seq_l, pref_l) = make_data(seq_len)

        # Run fused first (always works)
        r_fused = run_one(minimax_m3_index_prefill_fused_triton, "fused", index_q, ik_cache, bt, cu_q, seq_l, pref_l, seq_len, seq_len)
        # Then try unfused (may fail due to autotune config)
        r_unfused = run_one(minimax_m3_index_prefill_triton, "unfused", index_q, ik_cache, bt, cu_q, seq_l, pref_l, seq_len, seq_len)

        if r_fused is not None and r_unfused is not None:
            match_mask = r_fused == r_unfused
            total_el = r_fused.numel()
            match_n = match_mask.sum().item()
            if match_n == total_el:
                print(f"    COMPARISON: ALL MATCH ({total_el})")
            else:
                print(f"    COMPARISON: {match_n}/{total_el} match ({100*match_n/total_el:.1f}%)")
        elif r_fused is not None:
            # Fused ran successfully even if unfused didn't - check basic correctness
            topk_val = r_fused[0, 0, :5]
            print(f"    fused-only validation: first query first head topk={topk_val}")

        del index_q, ik_cache
        if r_fused is not None:
            del r_fused
        if r_unfused is not None:
            del r_unfused
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
