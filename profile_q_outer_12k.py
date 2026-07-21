"""Profile Q-outer GQA per-layer time at 12k context.

Compare with KV-outer profile to quantify the gap.
"""

import os
import sys
import time
import torch

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "4,0,2,1,3,5"

sys.path.insert(0, "/mnt/nvme2n1/gallama2/minimaxm3/exllamav3")

from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.constants import PAGE_SIZE

model_dir = "/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090"

config = Config.from_directory(model_dir)
model = Model.from_config(config)
cache = Cache(model, max_num_tokens=12800, max_batch_size=1)
max_chunk_size = 4096

use_per_device = [88, 28, 21, 21, 21, 21]

print("Loading model...")
model.load(
    use_per_device=use_per_device,
    progressbar=True,
    max_batch_size=1,
    max_chunk_size=max_chunk_size,
    verbose=False,
)
print("Loaded.")

tokenizer = Tokenizer.from_config(config)

# Generate a plain-text prompt with enough tokens
# Use a repetitive text to get 12k+ tokens
base_text = (
    "The quick brown fox jumps over the lazy dog. "
    "Pack my box with five dozen liquor jugs. "
    "How vexingly quick daft zebras jump. "
)
# Generate text via tokenizer directly
text = ""
while True:
    text += base_text
    tokens = tokenizer.encode(text)
    if tokens.shape[-1] >= 12000:
        break
input_ids = tokens[:, :12000]
print(f"Prompt tokens: {input_ids.shape[-1]}")

num_pages = cache.max_num_tokens // PAGE_SIZE
block_table = torch.arange(num_pages, dtype=torch.int32).unsqueeze(0)

prefill_ids = input_ids[:, :-1]

# Mode: hybrid (Q-outer)
mode = "hybrid"
base_params = {
    "minimax_m3_sparse_attention": mode,
    "minimax_m3_sparse_kv_outer_profile": 3,  # profile layer 3
    "attn_mode": "flash_attn",
    "block_table": block_table,
    "cache": cache,
}

prefill_chunk_size = 4096

# Warmup chunks first
print("Warming up...")
for chunk_start in range(0, prefill_ids.shape[-1], prefill_chunk_size):
    chunk_end = min(chunk_start + prefill_chunk_size, prefill_ids.shape[-1])
    if chunk_end - chunk_start < prefill_chunk_size:
        break
    chunk_ids = prefill_ids[:, chunk_start:chunk_end]
    wp = dict(base_params)
    wp["cache_seqlens"] = torch.full((input_ids.shape[0],), chunk_start, dtype=torch.int32)
    model.prefill(chunk_ids, params=wp)
torch.cuda.synchronize(4)
print("Warmup done.")

# Now profile
print("\nProfiling hybrid Q-outer at 12k...")
for chunk_start in range(0, prefill_ids.shape[-1], prefill_chunk_size):
    chunk_end = min(chunk_start + prefill_chunk_size, prefill_ids.shape[-1])
    if chunk_end - chunk_start < prefill_chunk_size:
        break
    chunk_ids = prefill_ids[:, chunk_start:chunk_end]
    pp = dict(base_params)
    pp["cache_seqlens"] = torch.full((input_ids.shape[0],), chunk_start, dtype=torch.int32)

    t0 = time.perf_counter()
    model.prefill(chunk_ids, params=pp)
    torch.cuda.synchronize(4)
    t1 = time.perf_counter()
    print(f"  chunk [{chunk_start}:{chunk_end}] wall_time={(t1 - t0)*1000:.1f}ms")
print("\nProfile done. Look for Q_OUTER_PROFILE lines above.")
