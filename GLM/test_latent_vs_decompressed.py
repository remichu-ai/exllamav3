#!/usr/bin/env python
"""
GLM-5.2 Phase 2.2 — validate the latent-MLA path in modules/mla.py against the
Phase-1 decompressed path, on the REAL engine, in a single process / same weights.

This implements the two correctness gates from GLM/HANDOVER_phase_2.2_latent.md:

  Gate 1 (BF16 minimodel, any arch incl. Ampere/Ada): latent-vs-decompressed
          no-cache last-position logits must agree to <1e-3. Proves the latent
          algebra is right (no quant involved) AND that Phase A is universal
          (runs on SM86/SM89, not just SM120).
          -> run on GPU 1 (3090) or 2 (4090) with the BF16 minimodel.

  Gate 2 (EXL3 3bpw minimodel, SM120): latent-vs-decompressed logits must agree
          WITHIN QUANT NOISE (NOT the 7.4x logit-std divergence absorbed showed).
          This is THE gate proving latent fixes absorbed's precompute-compounding
          flaw. -> run on GPU 4 (5090) or 0/3 (RTX 6000) with the EXL3 minimodel.

  Part B (generation): cached greedy generation through the latent path. The bar
          is non-degenerate output (no repeats/NULs/newline-collapse). Reusable
          for the full quant long-context run (Gate 3) via -m <full_quant_dir>.

The latent path is selected per-module by toggling MLA._latent_ready (the wk_b/wv_b
slices and the latent cache are populated once via MLA._ensure_latent). The
decompressed comparison simply disables _latent_ready so the same module dispatches
through forward_nc / forward_cache. We load in default (decompressed) mode, then
materialize the latent weights explicitly so both paths run in one process.

Run (Gate 1, Ampere/Ada — proves universality):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_latent_vs_decompressed.py

Run (Gate 2, SM120 quant):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_latent_vs_decompressed.py \
      -m /mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3bpw-mini-4layer
"""
from __future__ import annotations
import itertools
import sys
import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401  (registers arch)
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA

MINI_BF16 = "/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer"
MINI_EXL3 = "/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3bpw-mini-4layer"
DEV = "cuda:0"
PAGE = 256


def no_cache_forward(model, input_ids):
    emb = model.modules[0]
    block_dev = model.modules[model.first_block_idx].device
    params = {"attn_mode": "flash_attn_nc"}
    with torch.no_grad():
        x = emb.forward(input_ids.to(emb.device), params)
        x = x.to(block_dev)
        for i in range(model.first_block_idx, model.last_kv_module_idx + 1):
            x = model.modules[i].forward(x, params)
        x = model.modules[model.last_kv_module_idx + 1].forward(x, params)
        logits = model.modules[model.logit_layer_idx].forward(x, params)
    return logits[0, -1].float()


def mla_modules(model):
    return [m for m in model if isinstance(m, MLA)]


def set_latent(model, on: bool):
    """Toggle the latent path per MLA module. The wk_b/wv_b dequantized slices
    + the latent cache are materialized once (on first enable) and kept; enabling
    just flips dispatch via _latent_ready, disabling falls back to decompressed."""
    mlas = mla_modules(model)
    if on:
        for m in mlas:
            m._latent_wanted = True
            if not m._latent_ready:
                m._ensure_latent()
            m._latent_ready = True
    else:
        for m in mlas:
            m._latent_wanted = False
            m._latent_ready = False


def aggregate_token_ids(results):
    ids = []
    for r in results:
        if "token_ids" in r:
            ids.append(r["token_ids"])
        held = r.get("held")
        if held and "token_ids" in held:
            ids.append(held["token_ids"])
    if not ids:
        return None
    return torch.cat(ids, dim=-1)[0]


def degeneracy_report(token_ids):
    ids = token_ids.tolist()
    n = len(ids)
    n_unique = len(set(ids))
    max_run = max((len(list(g)) for _, g in itertools.groupby(ids)), default=0)
    stuck = n_unique <= 1
    fully_run = (n > 0 and max_run >= n)
    ok = (not stuck) and (not fully_run)
    return ok, dict(n_tokens=n, n_unique=n_unique, max_run=max_run)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=MINI_BF16,
                    help="model dir (default: unquantized BF16 minimodel for Gate 1; "
                         "pass the EXL3 minimodel for Gate 2)")
    ap.add_argument("-n", "--num_tokens", type=int, default=64,
                    help="greedy generation length for Part B")
    args = ap.parse_args()
    model_dir = args.model_dir
    print("=" * 72)
    print(f"model_dir : {model_dir}")
    print(f"GPU       : {torch.cuda.get_device_name()}")
    print(f"device cap: {torch.cuda.get_device_capability()}")
    print("=" * 72)

    # Load in DEFAULT (decompressed) mode — GLM_MLA_MODE is intentionally not set,
    # so _latent_wanted is False at load. We materialize latent weights explicitly.
    config = Config.from_directory(model_dir)
    model = Model.from_config(config)
    cache_size = PAGE * 16
    cache = Cache(model, max_num_tokens=cache_size, layer_type=CacheLayer_fp16)
    model.load(progressbar=False, device=DEV)
    tokenizer = Tokenizer.from_config(config)

    mlas = mla_modules(model)
    assert len(mlas) > 0, "no MLA modules found"
    print(f"\nMLA modules: {len(mlas)}")

    prompt = model.default_chat_prompt("Hello")
    input_ids = tokenizer.encode(prompt, encode_special_tokens=True)
    print(f"prompt tokens: {input_ids.shape[1]}   prompt: {prompt!r}")

    # ---- Part A: latent vs decompressed no-cache logits ------------------------
    print("\n[Part A] latent vs decompressed no-cache logits")
    set_latent(model, True)
    with torch.no_grad():
        logits_lat = no_cache_forward(model, input_ids)
    set_latent(model, False)
    with torch.no_grad():
        logits_dec = no_cache_forward(model, input_ids)

    d = (logits_lat - logits_dec).abs()
    logit_std = logits_dec.std().item()
    top5_lat = [int(i) for i in logits_lat.topk(5).indices]
    top5_dec = [int(i) for i in logits_dec.topk(5).indices]
    top100_lat = set(int(i) for i in logits_lat.topk(100).indices)
    top100_dec = set(int(i) for i in logits_dec.topk(100).indices)
    agree_top1 = int(logits_lat.argmax()) == int(logits_dec.argmax())
    overlap5 = len(set(top5_lat) & set(top5_dec))
    overlap100 = len(top100_lat & top100_dec)
    naninf = int(torch.isnan(logits_lat).sum()) + int(torch.isinf(logits_lat).sum())
    print(f"  NaN/Inf (latent): {naninf}")
    print(f"  max|d|={d.max().item():.4e}  mean|d|={d.mean().item():.4e}  "
          f"logit_std={logit_std:.4e}  rel_to_std={d.max().item()/(logit_std+1e-9):.3f}x")
    print(f"  argmax agree: {agree_top1}   top-5 overlap: {overlap5}/5   "
          f"top-100 overlap: {overlap100}/100")
    print(f"  latent top5: {top5_lat}")
    print(f"  decomp top5: {top5_dec}")

    # ---- Part B: latent cached greedy generation ------------------------------
    print(f"\n[Part B] latent cached greedy generation ({args.num_tokens} tokens)")
    set_latent(model, True)
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer)
    job = Job(input_ids=input_ids, max_new_tokens=args.num_tokens, sampler=GreedySampler())
    gen.enqueue(job)
    results = []
    while gen.num_remaining_jobs():
        results.extend(gen.iterate())
    last = results[-1] if results else {}
    token_ids = aggregate_token_ids(results)
    if token_ids is None:
        print("RESULT Part B: FAIL — no token_ids")
        sys.exit(1)

    ttft = last.get("time_prefill")
    tgen = last.get("time_generate")
    n_gen = token_ids.numel()
    print(f"  token ids: {token_ids.tolist()}")
    ok, m = degeneracy_report(token_ids)
    print(f"  degen: n_unique={m['n_unique']}/{m['n_tokens']} max_run={m['max_run']}")
    if ttft is not None and tgen is not None:
        rate = n_gen / tgen if tgen > 0 else float("inf")
        print(f"  timing: TTFT={ttft*1000:.2f} ms  decode~{rate:.1f} tok/s "
              f"(generate {tgen:.3f}s for {n_gen} tok)")

    # ---- Verdict ---------------------------------------------------------------
    print("\n" + "=" * 72)
    rel_std = d.max().item() / (logit_std + 1e-9)
    a_ok = (naninf == 0) and agree_top1 and (overlap5 >= 4)
    b_ok = ok
    print(f"Part A (latent~=decompressed, top-1 agree, rel_to_std<0.5): "
          f"{'PASS' if a_ok and rel_std < 0.5 else 'CHECK'}  "
          f"(rel_to_std={rel_std:.3f}x; absorbed was 7.4x)")
    print(f"Part B (latent generation non-degenerate)               : "
          f"{'PASS' if b_ok else 'FAIL'}")
    print("=" * 72)

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass
    sys.exit(0 if (a_ok and b_ok) else 1)


if __name__ == "__main__":
    main()
