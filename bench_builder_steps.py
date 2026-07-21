"""Profile each step of the KV-outer builder individually at 12k scale."""

import time
import torch

device = torch.device("cuda:0")

N = 65536
NUM_BUCKETS = 64  # batch * max_sparse_blocks
BLOCK_Q = 16
TOP_K = 16

torch.manual_seed(42)

sort_keys = torch.randint(0, NUM_BUCKETS, (N,), dtype=torch.int64, device=device)
valid_queries = torch.randint(0, 4096, (N,), dtype=torch.int64, device=device)
valid_pos = torch.arange(N, dtype=torch.int64, device=device)


def timed(label, fn):
    # warmup once
    _ = fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    print(f"  {label:40s} {ms:8.3f}ms")
    return result


print("Builder step profiling (65K entries, 64 buckets):\n")

# 1. argsort
order = timed("argsort (stable)", lambda: torch.argsort(sort_keys, stable=True))

# 2. Gather queries and slots
sq = timed("gather valid_queries[order]", lambda: valid_queries[order].to(torch.int32).contiguous())
ss = timed("gather slots[order]", lambda: (valid_pos[order] - valid_queries[order] * TOP_K).to(torch.int32).contiguous())

# 3. bincount
sorted_keys_cast = sort_keys[order].to(torch.int32)
counts = timed("bincount", lambda: torch.bincount(sorted_keys_cast, minlength=NUM_BUCKETS).to(torch.int32))

# 4. cumsum row_offsets
row_offsets = timed("row_offsets from cumsum", lambda: (
    torch.cat([torch.zeros(1, dtype=torch.int32, device=device), torch.cumsum(counts, dim=0)])
))

# 5. tile_counts
tile_counts = timed("tile_counts = div", lambda: torch.div(counts + BLOCK_Q - 1, BLOCK_Q, rounding_mode="floor"))
total_tiles = int(tile_counts.sum().item())

# 6. tile_keys
row_ids = torch.arange(NUM_BUCKETS, dtype=torch.int32, device=device)
tile_keys = timed("tile_keys (repeat_interleave)", lambda: torch.repeat_interleave(row_ids, tile_counts).contiguous())

# 7. tile_base
tile_base = timed("tile_base (cumsum)", lambda: torch.cumsum(tile_counts, dim=0) - tile_counts)

# 8. tile_base_for_tile
tile_base_ft = timed("tile_base_for_tile (repeat_interleave)", lambda: torch.repeat_interleave(tile_base, tile_counts))

# 9. tile_idx
tile_idx = timed("tile_idx (arange - tile_base)", lambda: torch.arange(total_tiles, dtype=torch.int32, device=device) - tile_base_ft)

# 10. tile_starts
tile_starts = timed("tile_starts (gather + multiply)", lambda: (row_offsets[tile_keys.to(torch.long)] + tile_idx * BLOCK_Q).contiguous())

# Summary
print(f"\n  total tiles: {total_tiles}")

# Also benchmark the full function for reference
print(f"\nFull function benchmark (from module):")
from exllamav3.modules.minimax_m3_sparse_attn import _minimax_m3_build_kv_outer_tiles
topk_head = torch.randint(0, NUM_BUCKETS, (4096, 16), dtype=torch.int32, device=device)

# warmup
_ = _minimax_m3_build_kv_outer_tiles(topk_head, 1, 4096, NUM_BUCKETS, BLOCK_Q, deduplicate_blocks=False)
torch.cuda.synchronize()

t0 = time.perf_counter()
result = _minimax_m3_build_kv_outer_tiles(topk_head, 1, 4096, NUM_BUCKETS, BLOCK_Q, deduplicate_blocks=False)
torch.cuda.synchronize()
full_ms = (time.perf_counter() - t0) * 1000
if result is not None:
    tk, ts, ro, sq2, ss2 = result
    print(f"  Full builder: {full_ms:.3f}ms, {tk.shape[0]} tiles, {sq2.shape[0]} entries")
