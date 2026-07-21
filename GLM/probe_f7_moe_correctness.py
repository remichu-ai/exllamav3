#!/usr/bin/env python
"""
F7_moe_kernel §6.2 correctness gate (per-layer isolated comparison).

Verifies the tiled fused exl3_moe kernel produces the same routed-MoE output as
the per-expert torch reference loop, for the SAME input. Isolates the kernel
difference without residual-stream compounding.

Method: run one prefill on medium10 to capture each BlockSparseMLP layer's
INPUT (the hidden state feeding the MoE). Then for each captured input, replay
the BSM forward under two configs and compare:
  (A) NEW tiled fused kernel: fused_mode_buffers active (production path).
  (B) REFERENCE: fused_mode_buffers nulled -> per-expert torch loop.

Both A and B receive the IDENTICAL input, so routing is identical and any
divergence is purely the MoE expert compute (kernel FP order). This is the
correct per-layer comparison the handover asks for; a cascaded two-run
comparison compounds FP noise through the residual stream and is inconclusive.

NOTE: the reference torch path and the fused C++ kernel use different GEMM
implementations (exl3 module forward vs exl3 trellis in-kernel GEMM) and
different scatter orders (index_add_ vs atomicAdd). Same class of FP noise as
existing cross-path differences.

Usage (medium10 on a single 6000 Pro):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \\
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \\
  GLM_MLA_MODE=latent GLM_DSA_SPARSE=0 GLM_MLA_ABSORBED=0 \\
  /home/remichu/miniconda3/envs/exl_glm/bin/python -u GLM/probe_f7_moe_correctness.py \\
    -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0-medium10 \\
    -L 2048 --max_chunk 2048 --reserve_per_device 60
"""
from __future__ import annotations
import argparse
import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
from exllamav3.generator.sampler import GreedySampler

PAGE = 256


def build_long_prompt(tokenizer, n):
    base = "The quick brown fox jumps over the lazy dog. " * 4
    ids = tokenizer.encode(base, encode_special_tokens=True)
    reps = max(1, (n + ids.shape[1] - 1) // ids.shape[1])
    return ids.repeat(1, reps)[:, :n].contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", required=True)
    ap.add_argument("-L", "--ctx", type=int, default=2048)
    ap.add_argument("--max_chunk", type=int, default=2048)
    ap.add_argument("--reserve_per_device", type=float, default=60.0)
    ap.add_argument("--atol", type=float, default=1e-2)
    ap.add_argument("--rtol", type=float, default=1e-2)
    args = ap.parse_args()

    print("=" * 74)
    print("F7_moe_kernel §6.2: tiled fused kernel vs per-expert torch reference")
    print("(per-layer isolated: same input -> compare MoE output)")
    print(f"model: {args.model_dir}  ctx={args.ctx}  max_chunk={args.max_chunk}")
    print(f"tolerance: atol={args.atol}  rtol={args.rtol}")
    print("=" * 74)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_total = ((args.ctx + args.max_chunk + PAGE - 1) // PAGE) * PAGE
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)
    model.load(progressbar=False, autosplit_no_forward=True,
               reserve_per_device=args.reserve_per_device)

    bsm_layers = []
    for m in model.modules:
        mlp = getattr(m, "mlp", None)
        if isinstance(mlp, BlockSparseMLP):
            bsm_layers.append(mlp)
    if not bsm_layers:
        print("!! no BlockSparseMLP layers found")
        return
    print(f"[load] {len(bsm_layers)} BlockSparseMLP layer(s); "
          f"num_experts={bsm_layers[0].num_experts} "
          f"top_k={bsm_layers[0].num_experts_per_tok} "
          f"f_threshold={bsm_layers[0].f_threshold} "
          f"fused={bsm_layers[0].fused_mode_buffers is not None}")

    tokenizer = Tokenizer.from_config(config)
    input_ids = build_long_prompt(tokenizer, args.ctx)
    print(f"[prompt] {input_ids.shape[1]} tokens; cache={cache_total}\n")

    # --- Capture each BSM layer's INPUT during a real prefill ---
    # We only need the prefill chunk (shape [1, C, H], C = chunk tokens) to
    # exercise overflow (top experts get 800-2000 tokens at chunk 2048).
    # Capture the first prefill-chunk input per layer; skip decode (bsz=1) since
    # that uses bc.run_bsz1, not the fused kernel.
    captured = []  # list of (layer_idx, x_input_clone)
    originals = []

    def make_capture(layer_idx):
        bsm = bsm_layers[layer_idx]
        orig = bsm.forward

        def wrapped(x, params, out_dtype=None):
            # Only capture prefill-chunk-sized inputs (bsz > f_threshold and
            # 2D-hidden shape), not decode (bsz==1).
            y_shape = x.view(-1, bsm.hidden_size).shape
            if y_shape[0] > bsm.f_threshold and len(captured) < len(bsm_layers):
                captured.append((layer_idx, x.detach().clone()))
            return orig(x, params, out_dtype=out_dtype)

        return orig, wrapped

    for i in range(len(bsm_layers)):
        orig, wrapped = make_capture(i)
        originals.append((bsm_layers[i], orig))
        bsm_layers[i].forward = wrapped

    print("--- capturing BSM inputs during prefill ---")
    try:
        gen = Generator(model=model, cache=cache, tokenizer=tokenizer,
                        max_chunk_size=args.max_chunk)
        job = Job(input_ids=input_ids, max_new_tokens=1, sampler=GreedySampler())
        gen.enqueue(job)
        while gen.num_remaining_jobs():
            gen.iterate()
        torch.cuda.synchronize()
    finally:
        for bsm, orig in originals:
            bsm.forward = orig

    print(f"[capture] {len(captured)} prefill-chunk BSM input(s)\n")
    if not captured:
        print("!! no prefill-chunk inputs captured")
        return

    # Build a minimal params dict for isolated BSM replay. The BSM forward only
    # needs params for routing broadcast (single-GPU -> routing is local) and
    # the alt_residual path (not used here). We pass an empty backend stub.
    class _LocalBackend:
        def broadcast(self, *a, **kw): pass
    replay_params = {"backend": _LocalBackend()}

    # --- Per-layer isolated A/B ---
    saved_fused = [bsm.fused_mode_buffers for bsm in bsm_layers]
    print("=" * 74)
    print(f"{'lyr':>4} {'shape':>20} {'max_abs':>12} {'rel':>12} "
          f"{'ref_absmax':>12} {'allclose':>9}")
    print("-" * 74)
    all_ok = True
    worst = 0.0
    with torch.inference_mode():
        for layer_idx, x_in in captured:
            bsm = bsm_layers[layer_idx]
            # (A) fused (tiled kernel)
            bsm.fused_mode_buffers = saved_fused[layer_idx]
            out_a = bsm.forward(x_in, replay_params).float().clone()
            # (B) non-fused (per-expert torch reference)
            bsm.fused_mode_buffers = None
            out_b = bsm.forward(x_in, replay_params).float().clone()
            bsm.fused_mode_buffers = saved_fused[layer_idx]

            if out_a.shape != out_b.shape:
                print(f"{layer_idx:>4} SHAPE MISMATCH")
                all_ok = False
                continue
            diff = (out_a - out_b).abs()
            max_abs = diff.max().item()
            ref_absmax = out_b.abs().max().item()
            ref_mean = out_b.abs().mean().item()
            rel = max_abs / max(ref_mean, 1e-9)
            close = torch.allclose(out_a, out_b, atol=args.atol, rtol=args.rtol)
            worst = max(worst, rel)
            print(f"{layer_idx:>4} {str(tuple(out_a.shape)):>20} {max_abs:>12.4e} "
                  f"{rel:>12.4e} {ref_absmax:>12.4e} {'OK' if close else 'FAIL':>9}")
            if not close:
                all_ok = False

    print("-" * 74)
    print(f"RESULT: {'PASS' if all_ok else 'FAIL'}  (worst rel={worst:.4e})")
    if all_ok:
        print("  -> tiled fused kernel matches per-expert torch reference")
        print("     (same input) within FP noise. §6.2 PASSED.")
    else:
        print("  -> divergence exceeds tolerance. Investigate before proceeding.")

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
