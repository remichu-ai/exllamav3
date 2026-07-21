"""Quick smoke test: full MiniMax-M3 3-GPU TP load + one forward pass."""
import torch
from exllamav3 import Cache, Config, Model

MODEL_DIR = "/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090"
SEQ_LEN = 64
CACHE_SIZE = 256
MAX_CHUNK = 256


def main():
    num_dev = torch.cuda.device_count()
    config = Config.from_directory(MODEL_DIR)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=CACHE_SIZE, max_batch_size=1)

    # Spread across GPU 4 (96GB), GPU 0 (32GB), GPU 2 (24GB)
    reserve = [-1.0] * num_dev
    reserve[4] = 0.0  # RTX PRO 6000
    reserve[0] = 0.0  # RTX 5090
    reserve[2] = 0.0  # RTX 4090

    print(f"Loading full model across GPUs 4+0+2...")
    model.load(
        tensor_p=True,
        reserve_per_device=reserve,
        tp_output_device=4,
        tp_backend="nccl",
        progressbar=True,
        max_batch_size=1,
        max_chunk_size=MAX_CHUNK,
    )

    print(f"Running forward pass seq_len={SEQ_LEN}...")
    gen = torch.Generator()
    gen.manual_seed(42)
    ids = torch.randint(0, 200000, (1, SEQ_LEN), generator=gen, dtype=torch.long)

    block_table = torch.arange(cache.max_num_tokens // 64, dtype=torch.int32).unsqueeze(0)

    for start in range(0, SEQ_LEN, MAX_CHUNK):
        end = min(start + MAX_CHUNK, SEQ_LEN)
        params = {
            "attn_mode": "flash_attn",
            "block_table": block_table,
            "cache": cache,
            "cache_seqlens": torch.full((1,), start, dtype=torch.int32),
            "minimax_m3_dense_attn": True,
        }
        model.prefill(ids[:, start:end], params=params)

    torch.cuda.synchronize()

    params = {
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "cache": cache,
        "cache_seqlens": torch.full((1,), SEQ_LEN - 1, dtype=torch.int32),
        "minimax_m3_dense_attn": True,
    }
    logits = model.forward(ids[:, -1:], params=params)
    torch.cuda.synchronize()

    top1 = int(logits[0, -1].float().argmax().item())
    print(f"Top-1: {top1}")
    print(f"Logits shape: {logits.shape}, sum={logits.float().sum():.4f}")
    print("Full model 3-GPU TP smoke test PASSED")

    model.unload()


if __name__ == "__main__":
    main()
