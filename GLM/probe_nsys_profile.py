#!/usr/bin/env python
"""
Nsight Systems capture harness for GLM-5.2 prefill + decode.

Runs the full model with the production config and profiles measured decode
tokens after warm decode tokens in the same job have absorbed b12x CuTeDSL
compile and decode-graph captures. An optional separate warmup job remains for
profiles with enough memory to run two full prompts in one process.

  - "decode"       : one range around the timed decode tokens
  - "decode_tok"   : one range per timed decode token (inner)

Launch under nsys with capture-range gating so model load, prompt prefill,
warm decode, and any optional warmup job are NOT in the trace:

  /usr/local/cuda-13.2/bin/nsys profile \
    -t cuda,nvtx -s none --cpuctxsw=none \
    -c cudaProfilerApi --capture-range-end=stop \
    --cuda-graph-trace=node \
    -o GLM/logs/nsys_<name> \
    <env...> python -u GLM/probe_nsys_profile.py [args]

Config args mirror GLM/bench_step3_decode_vs_ctx.py (placement YAML, reserve,
dense_only vs sparse stack via env).
"""
from __future__ import annotations
import argparse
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
PADDING_TEXT = (
    "The quick brown fox jumps over the lazy dog near the old wooden bridge "
    "where the river bends sharply to the south before winding through the "
    "valley. Birds call from the canopy and the morning mist slowly lifts "
    "off the water as the sun climbs above the eastern ridge. "
)


def build_input_ids(tokenizer, model, target_len: int) -> torch.Tensor:
    reps = max(4, (target_len // 40) + 8)
    body = (PADDING_TEXT * reps).strip()
    chat = model.default_chat_prompt(
        "Read the following passage carefully, then continue it in the same "
        "style.\n\n" + body, None)
    ids = tokenizer.encode(chat, encode_special_tokens=True)
    if ids.shape[1] >= target_len:
        ids = ids[:, :target_len]
    else:
        pad = tokenizer.encode(PADDING_TEXT, encode_special_tokens=True)[0]
        need = target_len - ids.shape[1]
        ext = pad.repeat(1 + need // pad.numel())[:need].unsqueeze(0)
        ids = torch.cat([ids, ext], dim=1)
    return ids.contiguous()


def _sm120(dev: torch.device) -> bool:
    if dev is None or dev.type != "cuda":
        return False
    cap = torch.cuda.get_device_capability(dev)
    return (cap[0] * 10 + cap[1]) >= 120


def set_config(mlas, sparse: bool):
    os.environ["GLM_DSA_SPARSE"] = "1" if sparse else "0"
    extend_on = os.environ.get("GLM_MLA_B12X_EXTEND", "0") == "1"
    for m in mlas:
        m._b12x_latent_wanted = bool(sparse) and _sm120(m.device)
        m._b12x_extend_wanted = bool(sparse) and extend_on and _sm120(m.device)


def max_repeat_run(ids: list[int]) -> int:
    best = cur = 0
    last = None
    for t in ids:
        cur = cur + 1 if t == last else 1
        best = max(best, cur)
        last = t
    return best


def sync_all():
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def run_job(model, tokenizer, cache, input_ids, max_new: int, max_chunk: int,
            n_warm: int = 0, profile: bool = False):
    """One greedy job. If profile=True, start the profiler after n_warm
    generated tokens and wrap only the measured decode tokens in NVTX."""
    torch.cuda.empty_cache()
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer,
                    max_chunk_size=max_chunk)
    job = Job(input_ids=input_ids, max_new_tokens=max_new,
              sampler=GreedySampler())
    gen.enqueue(job)

    gen_ids = []
    timed = []
    n_decoded = 0
    first_token_seen = False
    profile_started = False
    ttft = None

    while gen.num_remaining_jobs():
        in_decode = first_token_seen
        if profile and in_decode and n_decoded >= n_warm and not profile_started:
            sync_all()
            torch.cuda.cudart().cudaProfilerStart()
            torch.cuda.nvtx.range_push("decode")
            profile_started = True
        if profile and in_decode and n_decoded >= n_warm:
            torch.cuda.nvtx.range_push("decode_tok")
        t0 = time.perf_counter()
        results = gen.iterate()
        dt = time.perf_counter() - t0
        if profile and in_decode and n_decoded >= n_warm:
            torch.cuda.nvtx.range_pop()
        got_eos = False
        for r in results:
            if r.get("time_prefill"):
                ttft = r.get("time_prefill")
            if r.get("stage") == "streaming":
                ids = r.get("token_ids")
                if ids is not None:
                    k = ids.shape[-1]
                    gen_ids.extend(ids.reshape(-1).tolist())
                    n_decoded += k
                    if n_decoded > n_warm:
                        timed.append(dt / k)
                if not first_token_seen:
                    first_token_seen = True
                if r.get("eos"):
                    got_eos = True
        if got_eos:
            break

    if profile_started:
        torch.cuda.nvtx.range_pop()   # decode
        sync_all()
        torch.cuda.cudart().cudaProfilerStop()

    mean_dt = sum(timed) / len(timed) if timed else float("nan")
    decode_toks = (1.0 / mean_dt) if mean_dt == mean_dt else float("nan")
    L = input_ids.shape[1]
    prefill_toks = (L / ttft) if (ttft and ttft > 0) else float("nan")
    ttft_ms = (ttft * 1000.0) if ttft else float("nan")
    return prefill_toks, ttft_ms, decode_toks, gen_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("--length", type=int, default=16384)
    ap.add_argument("--n_warm", type=int, default=2,
                    help="untimed decode tokens inside the PROFILED job before "
                         "the decode NVTX range opens")
    ap.add_argument("--n_meas", type=int, default=24,
                    help="decode tokens inside the decode NVTX range")
    ap.add_argument("--warm_new_tokens", type=int, default=8,
                    help="decode tokens in the UNPROFILED warmup job (absorbs "
                         "JIT + graph captures)")
    ap.add_argument("--cache_size", type=int, default=None)
    ap.add_argument("--max_chunk", type=int, default=2048)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", type=str,
                    default="GLM/glm5_2_placement_5gpu.yaml")
    ap.add_argument("--sparse", action="store_true",
                    help="enable the sparse stack (set_config sparse=True); "
                         "otherwise dense-only")
    ap.add_argument("--tensor_p", action="store_true",
                    help="Enable tensor-parallel segmented loading for placement YAMLs")
    ap.add_argument("--skip_warm_job", action="store_true")
    args = ap.parse_args()

    if "," in args.reserve:
        reserve = [float(x) for x in args.reserve.split(",")]
    else:
        reserve = float(args.reserve)
    max_new_tokens = args.n_warm + args.n_meas
    if not args.skip_warm_job:
        max_new_tokens = max(max_new_tokens, args.warm_new_tokens)
    min_cache_size = ((args.length + max_new_tokens + PAGE - 1) // PAGE) * PAGE
    cache_size = args.cache_size or min_cache_size
    if cache_size % PAGE:
        ap.error(f"--cache_size must be a multiple of {PAGE}")
    if cache_size < min_cache_size:
        ap.error(
            f"--cache_size {cache_size} is smaller than the required "
            f"capacity {min_cache_size}"
        )

    print("=" * 74)
    print(f"model_dir : {args.model_dir}")
    print(f"L={args.length} chunk={args.max_chunk} cache={cache_size} "
          f"sparse={args.sparse} n_warm={args.n_warm} n_meas={args.n_meas}")
    for k, v in sorted(os.environ.items()):
        if k.startswith(("GLM_", "EXL_")):
            print(f"  env {k}={v}")
    print("=" * 74, flush=True)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=cache_size, layer_type=CacheLayer_fp16)
    t0 = time.time()
    model.load(progressbar=True, autosplit_no_forward=True,
               reserve_per_device=reserve,
               segment_topology_yaml=args.placement_yaml,
               tensor_p=args.tensor_p)
    print(f"[load] {time.time() - t0:.1f}s; devices {model.active_devices}",
          flush=True)
    tokenizer = Tokenizer.from_config(config)
    mlas = [m for m in model if isinstance(m, MLA)]
    set_config(mlas, args.sparse)

    input_ids = build_input_ids(tokenizer, model, args.length)
    print(f"[enc] L={args.length} -> {input_ids.shape[1]} tokens", flush=True)

    if not args.skip_warm_job:
        t0 = time.time()
        pf, ttft, dec, _ = run_job(model, tokenizer, cache, input_ids,
                                   args.warm_new_tokens, args.max_chunk)
        print(f"[warm job] {time.time() - t0:.1f}s  prefill={pf:.1f} tok/s "
              f"(TTFT={ttft:.0f} ms)  decode={dec:.2f} tok/s", flush=True)

    t0 = time.time()
    pf, ttft, dec, gen_ids = run_job(
        model, tokenizer, cache, input_ids,
        args.n_warm + args.n_meas, args.max_chunk,
        n_warm=args.n_warm, profile=True)
    wall = time.time() - t0
    gen_text = tokenizer.decode(torch.tensor(gen_ids, dtype=torch.long)) if gen_ids else ""
    gen_text = gen_text.replace("\n", "\\n")[:120]
    print(f"[PROFILED] L={args.length} prefill={pf:.1f} tok/s "
          f"(TTFT={ttft:.0f} ms) decode={dec:.2f} tok/s wall={wall:.1f}s",
          flush=True)
    print(f"  gen: tokens={len(gen_ids)} unique={len(set(gen_ids))} "
          f"max_run={max_repeat_run(gen_ids)} text={gen_text!r}", flush=True)

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
