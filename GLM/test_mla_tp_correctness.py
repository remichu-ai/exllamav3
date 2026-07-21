#!/usr/bin/env python
"""
GLM-5.2 MLA tensor-parallel correctness gate (MTP-1).

Generates a fixed prompt under a given load topology and prints the greedy
token IDs + decoded text, so a TP run (segment_topology_yaml + tensor_p=True)
can be diffed token-for-token against the non-TP reference (the existing
placement YAML). The minimodel is single-GPU and CANNOT validate multi-GPU TP,
so this runs the FULL model.

TP is mathematically exact for greedy decoding: the per-layer all_reduce makes
every rank's logits identical, so a correct TP impl must reproduce the non-TP
greedy stream exactly (top1_agree = 1.0).

Run (TP+PP topology, 4 GPUs):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5,6,2 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
  GLM_MLA_MODE=latent GLM_MLA_B12X_LATENT=1 GLM_DSA_SPARSE=1 GLM_MLA_ABSORBED=0 \
  GLM_B12X_DECODE_GRAPH=1 GLM_IDX_DECODE_GRAPH=1 GLM_IDX_SCORE_KERNEL=1 GLM_IDX_SCORE_GRAPH=1 \
  exl_glm/python GLM/test_mla_tp_correctness.py \
    --placement_yaml GLM/glm5_2_tp2pp_topology.yaml --tensor_p \
    --reserve 16,16,5,2 --label tp

Run (non-TP reference, 5 GPUs):
  CUDA_VISIBLE_DEVICES=0,5,6,2,1 ... (same env) \
  exl_glm/python GLM/test_mla_tp_correctness.py \
    --placement_yaml GLM/glm5_2_placement_5gpu.yaml \
    --reserve 16,16,5,2,2 --label ref

Then diff the printed "TOKENIDS" lines.
"""
from __future__ import annotations
import argparse
import itertools
import sys
import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
PAGE = 256
PROMPT = "What is the capital of France? Answer in one short sentence."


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
                    nul_bytes=nul_bytes, newlines=newlines,
                    stuck=stuck, fully_run=fully_run, nl_collapse=nl_collapse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("--placement_yaml", required=True)
    ap.add_argument("--tensor_p", action="store_true",
                    help="Pass tensor_p=True (required for kind:tp segments).")
    ap.add_argument("--reserve", default="16,16,5,2")
    ap.add_argument("-n", "--max_new_tokens", type=int, default=32)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--label", default="run",
                    help="Label printed before each line for easy diffing.")
    args = ap.parse_args()

    reserve = ([float(x) for x in args.reserve.split(",")]
               if "," in args.reserve else float(args.reserve))

    print(f"[{args.label}] model={args.model_dir}")
    print(f"[{args.label}] visible={torch.cuda.device_count()} GPU(s)")
    for i in range(torch.cuda.device_count()):
        print(f"[{args.label}]   cuda:{i} = {torch.cuda.get_device_name(i)} "
              f"({torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB)")
    print(f"[{args.label}] placement={args.placement_yaml} tensor_p={args.tensor_p}")

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    # Load with autosplit_no_forward=True (matches profile_prefill / the working
    # probe): the load-time forward probe would otherwise re-run in every spawned
    # TP worker and OOM the shared pipeline devices. The cache below is used only
    # by the Generator after load.
    cache_total = max(4096, ((args.max_new_tokens + PAGE * 4 + PAGE - 1) // PAGE) * PAGE)
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)

    load_kwargs = dict(progressbar=False, autosplit_no_forward=True,
                       segment_topology_yaml=args.placement_yaml,
                       reserve_per_device=reserve)
    if args.tensor_p:
        load_kwargs["tensor_p"] = True
    model.load(**load_kwargs)
    print(f"[{args.label}] loaded; active_devices={model.active_devices}")

    tokenizer = Tokenizer.from_config(config)
    prompt_str = model.default_chat_prompt(args.prompt)
    input_ids = tokenizer.encode(prompt_str, encode_special_tokens=True)
    print(f"[{args.label}] prompt tokens={input_ids.shape[1]}")

    gen = Generator(model=model, cache=cache, tokenizer=tokenizer)
    job = Job(input_ids=input_ids, max_new_tokens=args.max_new_tokens,
              sampler=GreedySampler())
    gen.enqueue(job)
    results = []
    while gen.num_remaining_jobs():
        results.extend(gen.iterate())
    torch.cuda.synchronize()

    token_ids = aggregate_token_ids(results)
    if token_ids is None:
        print(f"[{args.label}] RESULT: FAIL — no token_ids captured")
        _cleanup(model)
        sys.exit(1)

    text = tokenizer.decode(token_ids, decode_special_tokens=True)
    ok, m = degeneracy_report(token_ids, text)

    last = results[-1] if results else {}
    ttft = last.get("time_prefill")
    tgen = last.get("time_generate")

    print(f"[{args.label}] TOKENIDS: {token_ids.tolist()}")
    print(f"[{args.label}] TEXT: {text!r}")
    print(f"[{args.label}] degen: n={m['n_tokens']} unique={m['n_unique']} "
          f"max_run={m['max_run']} nul={m['nul_bytes']} stuck={m['stuck']} "
          f"fully_run={m['fully_run']} nl_collapse={m['nl_collapse']}")
    if ttft is not None:
        print(f"[{args.label}] TTFT={ttft*1000:.1f} ms")
    if tgen is not None and tgen > 0:
        print(f"[{args.label}] decode={token_ids.numel()/tgen:.2f} tok/s "
              f"({tgen:.3f}s for {token_ids.numel()} tok)")

    overall = ok
    print(f"[{args.label}] OVERALL: {'PASS' if overall else 'FAIL'}")

    _cleanup(model)
    sys.exit(0 if overall else 1)


def _cleanup(model):
    try:
        for m in model.modules:
            m.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
