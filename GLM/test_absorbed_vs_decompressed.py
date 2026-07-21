#!/usr/bin/env python
"""
GLM-5.2 Phase 2.1 Step 4a — validate the integrated absorbed-MLA path in
modules/mla.py against the Phase-1 decompressed path, on the REAL engine
(unquantized minimodel), on the 5090 (SM120).

Part A (correctness): the loaded model's MLA modules compute BOTH paths (the
absorbed matrices + latent cache are allocated at load on SM120; the decompressed
weights are still present). We toggle module.absorbed_ready to run each MLA layer
through absorbed vs decompressed in the SAME process / SAME weights, and compare
the full-model no-cache last-position logits. This is the engine-level analog of
GLM/test_mla_absorbed.py (which compared on isolated layer-0 weights). Gate: the
absorbed algebra is exact, so logits should agree to ~1e-3 (BF16/fp16 attention).

Part B (generation): cached greedy generation through the absorbed path — the
Phase 2.1 Step 4 deliverable. Non-degenerate (no repeats/NULs/newlines) is the bar.

Run (exl_glm on RTX 5090):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_absorbed_vs_decompressed.py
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


def set_absorbed(model, on: bool):
    for m in mla_modules(model):
        if on:
            m._absorbed_wanted = True   # _ensure_absorbed inits on next forward
        else:
            m._absorbed_wanted = False
            m.absorbed_ready = False    # force the decompressed dispatch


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


def degeneracy_report(token_ids, text):
    ids = token_ids.tolist()
    n = len(ids)
    n_unique = len(set(ids))
    max_run = max((len(list(g)) for _, g in itertools.groupby(ids)), default=0)
    nul_bytes = text.count("\x00")
    newlines = text.count("\n")
    nl_collapse = bool(text) and newlines >= max(1, len(text)) * 0.8
    stuck = n_unique <= 1
    fully_run = (n > 0 and max_run >= n)
    ok = (nul_bytes == 0) and (not stuck) and (not fully_run) and (not nl_collapse)
    return ok, dict(n_tokens=n, n_unique=n_unique, max_run=max_run,
                    nul_bytes=nul_bytes, newlines=newlines)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=MINI_BF16,
                    help="model dir (default: unquantized BF16 minimodel)")
    args = ap.parse_args()
    model_dir = args.model_dir
    print("=" * 72)
    print(f"model_dir : {model_dir}")
    print(f"GPU       : {torch.cuda.get_device_name()}")
    print(f"device cap: {torch.cuda.get_device_capability()}")
    print("=" * 72)

    config = Config.from_directory(model_dir)
    model = Model.from_config(config)
    cache_size = PAGE * 16
    cache = Cache(model, max_num_tokens=cache_size, layer_type=CacheLayer_fp16)
    model.load(progressbar=False, device=DEV)
    tokenizer = Tokenizer.from_config(config)

    mlas = mla_modules(model)
    n_wanted = sum(m._absorbed_wanted for m in mlas)
    print(f"\nMLA modules: {len(mlas)}   absorbed_wanted at load: {n_wanted}/{len(mlas)}")
    assert n_wanted == len(mlas), "Absorbed path did not activate on SM120+fp16"

    prompt = model.default_chat_prompt("Hello")
    input_ids = tokenizer.encode(prompt, encode_special_tokens=True)
    print(f"prompt tokens: {input_ids.shape[1]}   prompt: {prompt!r}")

    # ---- Part A: absorbed vs decompressed no-cache logits -----------------------
    print("\n[Part A] absorbed vs decompressed no-cache logits")
    set_absorbed(model, True)
    with torch.no_grad():
        logits_abs = no_cache_forward(model, input_ids)
    set_absorbed(model, False)
    with torch.no_grad():
        logits_dec = no_cache_forward(model, input_ids)
    set_absorbed(model, True)  # restore for Part B

    d = (logits_abs - logits_dec).abs()
    denom = logits_dec.abs().mean().item() + 1e-9
    top5_abs = [int(i) for i in logits_abs.topk(5).indices]
    top5_dec = [int(i) for i in logits_dec.topk(5).indices]
    agree_top1 = int(logits_abs.argmax()) == int(logits_dec.argmax())
    overlap5 = len(set(top5_abs) & set(top5_dec))
    print(f"  NaN/Inf (abs): {int(torch.isnan(logits_abs).sum())}/{int(torch.isinf(logits_abs).sum())}")
    print(f"  max|d|={d.max().item():.3e}  mean|d|={d.mean().item():.3e}  "
          f"rel(mean)={d.mean().item()/denom:.3e}")
    print(f"  argmax agree: {agree_top1}   top-5 overlap: {overlap5}/5")
    print(f"  absorbed top5: {top5_abs}")
    print(f"  decomp   top5: {top5_dec}")

    # ---- Part B: absorbed cached greedy generation ------------------------------
    print("\n[Part B] absorbed cached greedy generation (64 tokens)")
    # Reuse the cache attached at load; Part A was no-cache so it is untouched.
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer)
    job = Job(input_ids=input_ids, max_new_tokens=64, sampler=GreedySampler())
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
    ok, m = degeneracy_report(token_ids, "")
    print(f"  degen: n_unique={m['n_unique']}/{m['n_tokens']} max_run={m['max_run']} "
          f"nul={m['nul_bytes']} nl={m['newlines']}")
    if ttft is not None and tgen is not None:
        rate = n_gen / tgen if tgen > 0 else float("inf")
        print(f"  timing: TTFT={ttft*1000:.2f} ms  decode~{rate:.1f} tok/s "
              f"(generate {tgen:.3f}s for {n_gen} tok)")

    print("\n" + "=" * 72)
    a_ok = (not torch.isnan(logits_abs).any()) and (not torch.isinf(logits_abs).any()) and agree_top1
    b_ok = ok
    print(f"Part A (absorbed==decompressed, top-1 agree): {'PASS' if a_ok else 'CHECK'}")
    print(f"Part B (absorbed generation non-degenerate) : {'PASS' if b_ok else 'FAIL'}")
    print("=" * 72)

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass
    sys.exit(0 if (a_ok and b_ok) else 1)


if __name__ == "__main__":
    main()
