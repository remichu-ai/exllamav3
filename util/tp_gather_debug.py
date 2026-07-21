"""Compare GPU 4's lm_head output between 1-GPU TP and 2-GPU TP."""
import json, torch, sys
from pathlib import Path
from exllamav3 import Cache, Config, Model
from exllamav3.constants import PAGE_SIZE
from exllamav3.modules import gather as gather_mod

MODEL_DIR = "/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-mini-4layer-sandwich"
REFERENCE = "tests/fixtures/minimax_m3_mini4_sandwich_hf_reference.json"
SEQ_LEN = 1025
CACHE_SIZE = 2048
MAX_CHUNK = 2048


def run_model(model_dir, tp_devices, tp_output_device, backend, use_per_device, monkey_patch=False):
    num_dev = torch.cuda.device_count()
    config = Config.from_directory(model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=CACHE_SIZE, max_batch_size=1)

    captured = {}

    if monkey_patch:
        original_fwd = gather_mod.OutputGather.forward

        def patched(self, x, params, out_dtype=None):
            captured["device"] = self.device
            captured["ldims"] = list(self.ldims)
            captured["gather_devices"] = list(self.gather_devices)
            if isinstance(x, torch.Tensor):
                captured["pre_gather"] = x.detach().cpu().clone()
            captured["x_shape"] = list(x.shape) if isinstance(x, torch.Tensor) else None
            return original_fwd(self, x, params, out_dtype)

        gather_mod.OutputGather.forward = patched

    use_per_device_padded = None
    if use_per_device is not None:
        use_per_device_padded = list(use_per_device)
        while len(use_per_device_padded) < num_dev:
            use_per_device_padded.append(-1.0)
        model.load(
            tensor_p=True, use_per_device=use_per_device_padded,
            tp_output_device=tp_output_device, tp_backend=backend,
            progressbar=False, max_batch_size=1,
            max_chunk_size=MAX_CHUNK, verbose=("auto" in sys.argv),
        )
    else:
        reserve = [-1.0] * num_dev
        if isinstance(tp_devices, list):
            for d in tp_devices:
                reserve[d] = 0.0
        else:
            reserve[tp_devices] = 0.0
        model.load(
            tensor_p=True, reserve_per_device=reserve,
            tp_output_device=tp_output_device, tp_backend=backend,
            progressbar=False, max_batch_size=1,
            max_chunk_size=MAX_CHUNK, verbose=("auto" in sys.argv),
        )

    with open(REFERENCE) as f:
        ref = json.load(f)
    input_ids = ref["cases"][str(SEQ_LEN)]["input_ids"]
    ids = torch.tensor([input_ids[:SEQ_LEN]], dtype=torch.long)

    for start in range(0, SEQ_LEN, MAX_CHUNK):
        end = min(start + MAX_CHUNK, SEQ_LEN)
        params = {
            "attn_mode": "flash_attn",
            "block_table": torch.arange(cache.max_num_tokens // PAGE_SIZE, dtype=torch.int32).unsqueeze(0),
            "cache": cache,
            "cache_seqlens": torch.full((1,), start, dtype=torch.int32),
            "minimax_m3_dense_attn": True,
        }
        model.prefill(ids[:, start:end], params=params)
    torch.cuda.synchronize()

    params = {
        "attn_mode": "flash_attn",
        "block_table": torch.arange(cache.max_num_tokens // PAGE_SIZE, dtype=torch.int32).unsqueeze(0),
        "cache": cache,
        "cache_seqlens": torch.full((1,), SEQ_LEN - 1, dtype=torch.int32),
        "minimax_m3_dense_attn": True,
    }
    logits = model.forward(ids[:, -1:], params=params)
    torch.cuda.synchronize()

    result = logits.detach().cpu().clone() if logits is not None else None
    model.unload()

    if monkey_patch:
        gather_mod.OutputGather.forward = original_fwd

    del model, cache
    torch.cuda.empty_cache()
    return result, captured


def main():
    # ── 1-GPU TP baseline ──
    print("=== 1-GPU TP (GPU 4, native) ===")
    logits_ref, _ = run_model(MODEL_DIR, [4], 4, "native", None)
    top1_ref = int(logits_ref[0, -1].float().argmax().item())
    print(f"Top-1: {top1_ref}")
    ref_all = logits_ref[0, 0].float()
    print(f"Logits sum: {ref_all.sum():.4f}, max: {ref_all.max():.4f} at {int(ref_all.argmax())}")

    # ── 2-GPU TP auto-split with monkey-patch ──
    print("\n=== 2-GPU TP auto-split (0,4, NCCL) with capture ===")
    logits_tp, captured = run_model(MODEL_DIR, [0, 4], 4, "nccl", None, monkey_patch=True)
    top1_tp = int(logits_tp[0, -1].float().argmax().item()) if logits_tp is not None else -1
    print(f"Top-1: {top1_tp}")

    if captured:
        print(f"\nCapture: device={captured.get('device')}, ldims={captured.get('ldims')}")
        pre = captured.get("pre_gather")
        if pre is not None:
            pre_flat = pre[0, 0].float()
            print(f"Pre-gather shape: {list(pre.shape)}, sum={pre_flat.sum():.4f}")

            ldims = captured.get("ldims", [0, 0])
            gpu0_dim = ldims[0] if len(ldims) > 0 else 0
            gpu4_dim = ldims[1] if len(ldims) > 1 else pre_flat.shape[0]

            print(f"\nGPU 4's pre-gather ({gpu4_dim} entries) vs ref[{gpu0_dim}:{gpu0_dim+gpu4_dim}]")
            ref_slice = ref_all[gpu0_dim : gpu0_dim + gpu4_dim]
            if ref_slice.shape[0] == gpu4_dim and gpu4_dim > 0:
                diff = (pre_flat - ref_slice).abs()
                print(f"  max_diff: {diff.max():.6f}")
                print(f"  mean_diff: {diff.mean():.6f}")
                # Compare top values
                top_pre = int(pre_flat.argmax().item())
                top_ref = int(ref_slice.argmax().item())
                print(f"  GPU4 top: local_idx={top_pre} global_idx={gpu0_dim+top_pre} val={pre_flat[top_pre]:.4f}")
                print(f"  Ref  top: local_idx={top_ref} global_idx={gpu0_dim+top_ref} val={ref_slice[top_ref]:.4f}")
            else:
                print(f"  Shape mismatch: pre={gpu4_dim}, ref_slice={ref_slice.shape[0]}")

    # ── Compare full logits ──
    if logits_tp is not None and logits_ref is not None:
        diff = (logits_tp.float() - logits_ref.float()).abs()
        print(f"\nFull logits diff: max={diff.max():.6f}, mean={diff.mean():.6f}")


if __name__ == "__main__":
    main()
