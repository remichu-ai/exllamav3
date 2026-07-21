"""Path A: Q-tile local KV reuse — K/V reuse ratio analysis.

Measures how many unique sparse blocks are shared within query tiles
of various sizes, to estimate the potential K/V load reduction
from local deduplication.
"""

import torch

device = torch.device("cuda:0")
torch.manual_seed(42)

Q_LEN = 4096
TOP_K = 16
N_KV = 4
MAX_BLOCKS = 64  # 12k context

# Simulate realistic topk with locality:
# Nearby queries (within 32 positions) tend to select similar blocks
topk = torch.zeros(N_KV, Q_LEN, TOP_K, dtype=torch.int32, device=device)
for h in range(N_KV):
    for q_idx in range(Q_LEN):
        block_offset = (q_idx // 32) % MAX_BLOCKS
        for t in range(TOP_K):
            topk[h, q_idx, t] = max(0, min(MAX_BLOCKS - 1, block_offset - t))

print("=" * 60)
print("Q-tile K/V reuse analysis (12k context, 64 blocks)")
print("=" * 60)
print(f"  queries: {Q_LEN}, topk slots: {TOP_K}, KV heads: {N_KV}")
print(f"  locality: queries within 32 positions share similar blocks")
print()

print(f"{'BLOCK_Q':>8}  {'unique/query':>15}  {'K/V reduction':>15}  {'notes'}")
print(f"{'':->8}  {'':->15}  {'':->15}  {'':->40}")

for block_q in [1, 4, 8, 16, 32, 64, 128, 256]:
    num_tiles = Q_LEN // block_q
    total_blocks = 0
    total_unique = 0

    for kv_head in range(N_KV):
        for tile_idx in range(num_tiles):
            t_start = tile_idx * block_q
            t_end = t_start + block_q

            for slot in range(TOP_K):
                blocks = topk[kv_head, t_start:t_end, slot]
                total_blocks += block_q
                total_unique += len(torch.unique(blocks))

    avg_unique = total_unique / total_blocks
    reduction = (1 - avg_unique) * 100
    tiles_total = num_tiles * N_KV * TOP_K

    notes = ""
    if block_q == 1:
        notes = "baseline: Q-outer (per-query)"
    elif block_q == 4096:
        notes = "equivalent to full KV-outer"

    print(f"{block_q:>8}  {avg_unique:>15.4f}  {reduction:>14.1f}%  {notes}")

# Also test: how many unique blocks per slot across ALL queries?
# This tells us the maximum possible K/V sharing
print(f"\n{'=' * 60}")
print("Maximum possible K/V sharing (unique blocks across ALL queries):")
for kv_head in range(N_KV):
    for slot in range(TOP_K):
        all_blocks = topk[kv_head, :, slot]
        n_unique = len(torch.unique(all_blocks))
    print(f"  KV head {kv_head}: per-slot unique blocks = {n_unique}")

# Also show distribution for the most common tile size
block_q = 16
print(f"\n{'=' * 60}")
print(f"Detailed distribution for BLOCK_Q={block_q}:")
num_tiles = Q_LEN // block_q
unique_counts = []
for kv_head in range(N_KV):
    for tile_idx in range(num_tiles):
        t_start = tile_idx * block_q
        t_end = t_start + block_q
        for slot in range(TOP_K):
            blocks = topk[kv_head, t_start:t_end, slot]
            unique_counts.append(len(torch.unique(blocks)))

import collections
dist = collections.Counter(unique_counts)
print("  Unique blocks per (tile, slot):")
for k in sorted(dist):
    pct = dist[k] / len(unique_counts) * 100
    bar = "#" * int(pct)
    print(f"    {k:2d} unique: {dist[k]:5d} ({pct:5.1f}%) {bar}")
