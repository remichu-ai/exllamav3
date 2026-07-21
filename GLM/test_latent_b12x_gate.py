#!/usr/bin/env python
"""Step B gate: b12x FP8 latent decode vs BF16 latent SDPA reference.
Greedy generation token-IDs (match prefix), non-degeneracy, decode tok/s.
Uses reserve_per_device for the latent wk_b/wv_b headroom (Step D rebalances)."""
from __future__ import annotations
import argparse, itertools, time, torch
from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler

FULL = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw"
PAGE = 256

def agg_ids(results):
    ids=[]
    for r in results:
        if "token_ids" in r: ids.append(r["token_ids"])
        h=r.get("held")
        if h and "token_ids" in h: ids.append(h["token_ids"])
    return torch.cat(ids,dim=-1)[0] if ids else None

def run(model_dir, prompt, n, cs, reserve):
    config = Config.from_directory(model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=cs, layer_type=CacheLayer_fp16)
    model.load(progressbar=False, autosplit_no_forward=True, reserve_per_device=reserve)
    tok = Tokenizer.from_config(config)
    ids = tok.encode(model.default_chat_prompt(prompt, None), encode_special_tokens=True)
    gen = Generator(model=model, cache=cache, tokenizer=tok)
    gen.enqueue(Job(input_ids=ids, max_new_tokens=n, sampler=GreedySampler()))
    res=[]
    while gen.num_remaining_jobs(): res.extend(gen.iterate())
    last=res[-1]
    tids=agg_ids(res)
    tg=last.get("time_generate"); tt=last.get("time_prefill")
    dec = (tids.numel()/tg) if (tg and tg>0) else float("nan")
    for mm in model.modules:
        try: mm.unload()
        except: pass
    return tids, dec, (tt*1000 if tt else float("nan")), last.get("text","")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("-m","--model_dir",default=FULL)
    ap.add_argument("-p","--prompt",default="Hello! Can you briefly introduce yourself?")
    ap.add_argument("-n","--max_new_tokens",type=int,default=128)
    ap.add_argument("-cs","--cache_size",type=int,default=PAGE*8)
    ap.add_argument("-r","--reserve",type=float,default=2.0)
    ap.add_argument("--bf16",action="store_true",help="run only the BF16 latent reference (GLM_MLA_B12X_LATENT=0)")
    args=ap.parse_args()
    import os
    print(f"mode: B12X_LATENT={os.environ.get('GLM_MLA_B12X_LATENT','1')} reserve={args.reserve}")
    tids,dec,ttft,text = run(args.model_dir,args.prompt,args.max_new_tokens,args.cache_size,args.reserve)
    ids=tids.tolist()
    n=len(ids); nu=len(set(ids))
    mr=max((len(list(g)) for _,g in itertools.groupby(ids)),default=0)
    print(f"[timing] TTFT={ttft:.1f}ms decode~{dec:.2f} tok/s")
    print(f"[gen ids] {ids}")
    print(f"[gen text] {text!r}")
    print(f"[degen] n={n} unique={nu} max_run={mr}")

if __name__=="__main__":
    main()
