"""Compare 1-GPU vs 2-GPU TP on full MiniMax-M3 model (gather fix verification)."""
import torch, sys
from exllamav3 import Cache, Config, Model

MODEL_DIR = "/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090"
SEQ_LEN = 128
CACHE_SIZE = 512
MAX_CHUNK = 512


def run_model(model_dir, tp_devices, tp_output_device, backend, use_per_device):
    num_dev = torch.cuda.device_count()
    config = Config.from_directory(model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=CACHE_SIZE, max_batch_size=1)

    if use_per_device is not None:
        padded = list(use_per_device)
        while len(padded) < num_dev:
            padded.append(-1.0)
        model.load(
            tensor_p=True,
            use_per_device=padded,
            tp_output_device=tp_output_device,
            tp_backend=backend,
            progressbar=True,
            max_batch_size=1,
            max_chunk_size=MAX_CHUNK,
        )
    else:
        reserve = [-1.0] * num_dev
        for d in tp_devices:
            reserve[d] = 0.0
        model.load(
            tensor_p=True,
            reserve_per_device=reserve,
            tp_output_device=tp_output_device,
            tp_backend=backend,
            progressbar=True,
            max_batch_size=1,
            max_chunk_size=MAX_CHUNK,
        )

    # Use deterministic seed input
    gen = torch.Generator()
    gen.manual_seed(42)
    ids = torch.randint(0, 200000, (1, SEQ_LEN), generator=gen, dtype=torch.long)

    block_table = torch.arange(
        cache.max_num_tokens // 64, dtype=torch.int32
    ).unsqueeze(0)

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

    result = logits.detach().cpu().clone() if logits is not None else None
    model.unload()
    del model, cache
    torch.cuda.empty_cache()
    return result


def main():
    print("=== Full model 1-GPU TP (GPU 4, native) ===")
    logits_ref = run_model(MODEL_DIR, [4], 4, "native", None)
    top1_ref = int(logits_ref[0, -1].float().argmax().item())
    print(f"Top-1: {top1_ref}")
    ref_flat = logits_ref[0, 0].float()
    print(
        f"Logits sum: {ref_flat.sum():.4f}, max: {ref_flat.max():.4f} at {int(ref_flat.argmax())}"
    )

    print("\n=== Full model 2-GPU TP (0,4, NCCL) ===")
    logits_tp = run_model(MODEL_DIR, [0, 4], 4, "nccl", [80.0, 80.0])
    top1_tp = (
        int(logits_tp[0, -1].float().argmax().item())
        if logits_tp is not None
        else -1
    )
    print(f"Top-1: {top1_tp}")

    if logits_tp is not None and logits_ref is not None:
        diff = (logits_tp.float() - logits_ref.float()).abs()
        print(
            f"Full logits diff vs 1-GPU: max={diff.max():.6f}, mean={diff.mean():.6f}"
        )
        if diff.max() < 1.0:
            print("PASS: Full model 2-GPU TP matches 1-GPU baseline within fp16 tolerance")
        else:
            print("FAIL: Significant logit mismatch")
    else:
        print("FAIL: Could not get both results")


if __name__ == "__main__":
    main()
