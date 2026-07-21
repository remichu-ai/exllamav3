"""Quick prefill-only logit comparison between 1-GPU TP and 2-GPU TP."""
import argparse, json, hashlib, os, sys, time
from pathlib import Path
import torch
from exllamav3 import Cache, Config, Model
from exllamav3.constants import PAGE_SIZE

MODEL_DIR = "/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich"
REFERENCE = "tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json"


def stable_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.flatten().cpu().float().numpy().tobytes()).hexdigest()


def load_and_prefill(model_dir, tp_devices, tp_output_device, tp_backend,
                     use_per_device, input_ids, seq_len, cache_size, max_chunk_size):
    config = Config.from_directory(model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=cache_size, max_batch_size=1)
    num_dev = torch.cuda.device_count()

    if len(tp_devices) == 1:
        # Single-GPU TP
        reserve = [-1.0] * num_dev
        reserve[tp_output_device] = 0.0
        model.load(
            tensor_p=True, reserve_per_device=reserve,
            tp_output_device=tp_output_device, tp_backend=tp_backend,
            progressbar=False, max_batch_size=1, max_chunk_size=max_chunk_size,
            verbose=False,
        )
    else:
        if use_per_device is not None:
            upd = list(use_per_device)
            while len(upd) < num_dev:
                upd.append(-1.0)
            model.load(
                tensor_p=True, use_per_device=upd,
                tp_output_device=tp_output_device, tp_backend=tp_backend,
                progressbar=False, max_batch_size=1, max_chunk_size=max_chunk_size,
                verbose=True,
            )
        else:
            reserve = [-1.0] * num_dev
            for d in tp_devices:
                reserve[d] = 0.0
            model.load(
                tensor_p=True, reserve_per_device=reserve,
                tp_output_device=tp_output_device, tp_backend=tp_backend,
                progressbar=False, max_batch_size=1, max_chunk_size=max_chunk_size,
                verbose=True,
            )

    # Prefill only
    ids = torch.tensor([input_ids[:seq_len]], dtype=torch.long)
    chunk = min(max_chunk_size, seq_len)
    for start in range(0, seq_len, chunk):
        end = min(start + chunk, seq_len)
        params = {
            "attn_mode": "flash_attn",
            "block_table": torch.arange(cache.max_num_tokens // PAGE_SIZE, dtype=torch.int32).unsqueeze(0),
            "cache": cache,
            "cache_seqlens": torch.full((1,), start, dtype=torch.int32),
            "minimax_m3_dense_attn": True,
            "causal": True,
        }
        model.prefill(ids[:, start:end], params=params)

    torch.cuda.synchronize()

    # Get final prefill logits (decode one token)
    params = {
        "attn_mode": "flash_attn",
        "block_table": torch.arange(cache.max_num_tokens // PAGE_SIZE, dtype=torch.int32).unsqueeze(0),
        "cache": cache,
        "cache_seqlens": torch.full((1,), seq_len - 1, dtype=torch.int32),
        "minimax_m3_dense_attn": True,
    }
    logits = model.forward(ids[:, -1:], params=params)
    torch.cuda.synchronize()

    result = logits.detach().cpu().clone()
    model.unload()
    del model, cache
    torch.cuda.empty_cache()
    return result


def main():
    with open(REFERENCE) as f:
        ref = json.load(f)
    case = ref["cases"]["1025"]
    input_ids = case["input_ids"]
    seq_len = 1025
    cache_size = 2048
    max_chunk_size = 2048

    print("Device names:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])

    # 1-GPU TP (baseline)
    print("\n--- 1-GPU TP (GPU 4 only, native) ---")
    try:
        logits1 = load_and_prefill(MODEL_DIR, [4], 4, "native", None,
                                    input_ids, seq_len, cache_size, max_chunk_size)
        sha1 = stable_sha256(logits1)
        top5 = logits1[0, -1].float().topk(5)
        print(f"  SHA256: {sha1}")
        print(f"  Top-5: {top5.values.tolist()} -> {top5.indices.tolist()}")
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback; traceback.print_exc()
        logits1 = None

    # 2-GPU TP auto-split (NCCL)
    print("\n--- 2-GPU TP auto-split (0,4, NCCL) ---")
    try:
        logits2 = load_and_prefill(MODEL_DIR, [0, 4], 4, "nccl", None,
                                    input_ids, seq_len, cache_size, max_chunk_size)
        sha2 = stable_sha256(logits2)
        top5 = logits2[0, -1].float().topk(5)
        print(f"  SHA256: {sha2}")
        print(f"  Top-5: {top5.values.tolist()} -> {top5.indices.tolist()}")
        if logits1 is not None:
            diff = (logits1.float() - logits2.float()).abs()
            print(f"  vs 1-GPU: max_diff={diff.max():.6f}, mean_diff={diff.mean():.6f}")
            match = diff.max() < 1e-3
            print(f"  Match: {match}")
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback; traceback.print_exc()

    # 2-GPU TP auto-split (native)
    print("\n--- 2-GPU TP auto-split (0,4, native) ---")
    try:
        logits3 = load_and_prefill(MODEL_DIR, [0, 4], 4, "native", None,
                                    input_ids, seq_len, cache_size, max_chunk_size)
        sha3 = stable_sha256(logits3)
        top5 = logits3[0, -1].float().topk(5)
        print(f"  SHA256: {sha3}")
        print(f"  Top-5: {top5.values.tolist()} -> {top5.indices.tolist()}")
        if logits1 is not None:
            diff = (logits1.float() - logits3.float()).abs()
            print(f"  vs 1-GPU: max_diff={diff.max():.6f}, mean_diff={diff.mean():.6f}")
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback; traceback.print_exc()

    # 2-GPU TP forced split (NCCL)
    print("\n--- 2-GPU TP forced split (0,4, NCCL, use_per_device=5,-1,-1,-1,5,-1) ---")
    try:
        logits4 = load_and_prefill(MODEL_DIR, [0, 4], 4, "nccl",
                                    [5.0, -1.0, -1.0, -1.0, 5.0, -1.0],
                                    input_ids, seq_len, cache_size, max_chunk_size)
        sha4 = stable_sha256(logits4)
        top5 = logits4[0, -1].float().topk(5)
        print(f"  SHA256: {sha4}")
        print(f"  Top-5: {top5.values.tolist()} -> {top5.indices.tolist()}")
        if logits1 is not None:
            diff = (logits1.float() - logits4.float()).abs()
            print(f"  vs 1-GPU: max_diff={diff.max():.6f}, mean_diff={diff.mean():.6f}")
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback; traceback.print_exc()


if __name__ == "__main__":
    main()
