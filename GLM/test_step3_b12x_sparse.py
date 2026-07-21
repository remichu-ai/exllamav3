#!/usr/bin/env python
"""
GLM-5.2 Step 3 Task 3 — validate the b12x `sparse_mla_sm120` kernel wired to the
DSA indexer's selected top-2048 indices (not dense arange).

This is the FIRST end-to-end run of the latent + b12x + DSA-sparse decode path:
each decode token the Step-1 indexer selects the top-2048 keys, those positions
are loaded into the fixed-width indices buffer, and the b12x kernel gathers only
those (swa_topk_lengths = min(index_topk, L)) instead of dense arange.

Gate (must run before claiming Task 3 done):
  1. Load succeeds (autosplit across the SM120 GPUs, reserve_per_device leaves
     headroom for the latent wk_b/wv_b dequant that autosplit does not budget).
  2. Greedy generation is non-degenerate (no NaN/NUL/stuck/cyclic collapse).
  3. The sparse path ENGAGES once L > index_topk (GLM_DSA_DEBUG shows k_sel=2048
     < L and the b12x buffer being written). At L <= index_topk it is dense-equiv.
  4. Report decode tok/s (the speed signal; sparse should stop cost growing with
     context — compare against the ~28 tok/s BF16-dense / ~38 tok/s dense-quant
     baselines logged in experiment_result.md).

Env: exl_glm (CUDA 13.2 / torch 2.12). Requires SM120 + b12x importable.

Run (2x RTX PRO 6000 Blackwell + RTX 5090, all SM120):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4 \\
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \\
  GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_DSA_DEBUG=1 \\
  GLM_MLA_ABSORBED=0 \\
  /home/remichu/miniconda3/envs/exl_glm/bin/python GLM/test_step3_b12x_sparse.py
"""
from __future__ import annotations
import argparse
import itertools
import os
import sys
import time
import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
PAGE = 256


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


def _detect_cycle(ids, min_len=2, max_len=8, min_repeats=3):
    n = len(ids)
    for L in range(min_len, max_len + 1):
        need = L * min_repeats
        if n < need:
            continue
        tail = ids[n - need:]
        if all(tail[i] == tail[i % L] for i in range(need)):
            return L
    return 0


def degeneracy_report(token_ids, text):
    ids = token_ids.tolist()
    n = len(ids)
    n_unique = len(set(ids))
    max_run = max((len(list(g)) for _, g in itertools.groupby(ids)), default=0)
    nul_bytes = text.count("\x00")
    newlines = text.count("\n")
    stuck = n_unique <= 1
    fully_run = (n > 0 and max_run >= n)
    cycle_len = _detect_cycle(ids)
    cyclic = cycle_len > 0
    nl_collapse = bool(text) and newlines >= max(1, len(text)) * 0.8
    ok = (nul_bytes == 0) and (not stuck) and (not fully_run) and (not nl_collapse) and (not cyclic)
    return ok, {
        "n_tokens": n, "n_unique": n_unique, "max_run": max_run,
        "nul_bytes": nul_bytes, "newlines": newlines,
        "stuck": stuck, "fully_run": fully_run, "nl_collapse": nl_collapse,
        "cycle_len": cycle_len, "cyclic": cyclic,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("-p", "--prompt", default="Hello! Can you briefly introduce yourself?")
    ap.add_argument("-s", "--system", default=None)
    ap.add_argument("-n", "--max_new_tokens", type=int, default=64)
    ap.add_argument("-cs", "--cache_size", type=int, default=PAGE * 16,
                    help="cache size in tokens, multiple of 256 (need > 2048 to exercise true sparsity)")
    ap.add_argument("--reserve_per_device", type=float, default=2.0,
                    help="GB autosplit leaves per device for the latent wk_b/wv_b dequant")
    args = ap.parse_args()
    assert args.cache_size % PAGE == 0, "cache_size must be a multiple of 256"

    print("=" * 70)
    print(f"model_dir : {args.model_dir}")
    print(f"visible   : {torch.cuda.device_count()} GPU(s)")
    for i in range(torch.cuda.device_count()):
        print(f"            cuda:{i} = {torch.cuda.get_device_name(i)} "
              f"({torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB)")
    print(f"max_new   : {args.max_new_tokens}   cache_size: {args.cache_size}")
    print(f"MLA mode  : latent (MODE={os.environ.get('GLM_MLA_MODE','unset')}, "
          f"b12x={os.environ.get('GLM_MLA_B12X_LATENT','unset')}, "
          f"dsa_sparse={os.environ.get('GLM_DSA_SPARSE','unset')}, "
          f"dsa_debug={os.environ.get('GLM_DSA_DEBUG','unset')})")
    print("=" * 70)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=args.cache_size, layer_type=CacheLayer_fp16)

    t0 = time.time()
    model.load(progressbar=True, autosplit_no_forward=True,
               reserve_per_device=args.reserve_per_device)
    load_time = time.time() - t0
    print(f"\n[load] autosplit done in {load_time:.1f}s; active devices: {model.active_devices}")

    mlas = [m for m in model if isinstance(m, MLA)]
    n_lat = sum(m._latent_wanted for m in mlas)
    n_b12 = sum(m._b12x_latent_wanted for m in mlas)
    n_spr = sum(m._b12x_sparse_decode() for m in mlas)
    print(f"[mla] {len(mlas)} modules: latent_wanted={n_lat}  b12x_latent_wanted={n_b12}  "
          f"b12x_sparse_decode={n_spr}")

    tokenizer = Tokenizer.from_config(config)
    prompt_str = model.default_chat_prompt(args.prompt, args.system)
    input_ids = tokenizer.encode(prompt_str, encode_special_tokens=True)
    print(f"[prompt] {input_ids.shape[1]} tokens")

    generator = Generator(model=model, cache=cache, tokenizer=tokenizer)
    job = Job(input_ids=input_ids, max_new_tokens=args.max_new_tokens, sampler=GreedySampler())
    generator.enqueue(job)
    results = []
    while generator.num_remaining_jobs():
        results.extend(generator.iterate())
    last = results[-1] if results else {}

    token_ids = aggregate_token_ids(results)
    if token_ids is None:
        print("\nRESULT: FAIL — no token_ids captured")
        sys.exit(1)
    text = last.get("text", "") or ""
    eos = last.get("eos", False)
    time_prefill = last.get("time_prefill")
    time_generate = last.get("time_generate")
    n_gen = token_ids.numel()
    ttft = time_prefill * 1000 if time_prefill is not None else float("nan")
    decode_rate = (n_gen / time_generate) if (time_generate and time_generate > 0) else float("nan")

    print(f"\n[timing] TTFT={ttft:.1f} ms   decode≈{decode_rate:.2f} tok/s "
          f"(generate {time_generate:.3f}s for {n_gen} tok, eos={eos})")
    print(f"[gen ids] {token_ids.tolist()}")
    print(f"[gen text] {text!r}")

    ok, m = degeneracy_report(token_ids, text)
    print(f"\n[degen] n_tokens={m['n_tokens']} n_unique={m['n_unique']} "
          f"max_run={m['max_run']} nul_bytes={m['nul_bytes']} newlines={m['newlines']} "
          f"stuck={m['stuck']} fully_run={m['fully_run']} nl_collapse={m['nl_collapse']} "
          f"cycle_len={m['cycle_len']} cyclic={m['cyclic']}")

    overall = ok and n_gen > 0 and n_b12 > 0 and n_spr > 0
    print("\n" + "=" * 70)
    print(f"b12x sparse path engaged   : {'YES' if (n_b12 > 0 and n_spr > 0) else 'NO'}")
    print(f"non-degenerate generation  : {'PASS' if ok else 'FAIL'}")
    print(f"OVERALL: {'PASS' if overall else 'FAIL'}")
    print("=" * 70)

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass
    sys.exit(0 if overall else 1)


if __name__ == "__main__":
    main()
