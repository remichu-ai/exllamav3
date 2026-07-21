#!/usr/bin/env python
"""
Nsys capture probe for the GLM generic-MTP target-verify decode loop.

Runs a small MTP generation job and gates a cudaProfilerStart/Stop window
around the measured decode iterations, with NVTX ranges compatible with
GLM/analyze_nsys_sqlite.py:

  - "decode"      one range over all measured windows
  - "decode_tok"  one range per generator.iterate() call (= one verify window)

Intended launch (production eager D3/S=4 32k shape):

  /usr/local/cuda/bin/nsys profile -t cuda,nvtx -s none --cpuctxsw=none \
    -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
    -o GLM/logs/nsys_mtp_d3_32k \
    <production env> python -u GLM/probe_mtp_nsys_profile.py \
      -m /mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1 \
      --mtp_model_dir /mnt/nvme2n1/gallama2/models/GLM-5.2-MTP-exl3-3.0bpw-mul1-fp16-fusion \
      --length 32768 --n_warm 4 --n_meas 48 --num_draft_tokens 3 \
      --max_chunk 2048 --reserve 4,4,1,0.5,0.5,0.5,0.5,0.5 \
      --placement_yaml GLM/glm5_2_placement_8gpu_3bpw_64k.yaml --tensor_p \
      --natural_text

No region profiling, no runtime patching: production kernels only.
"""
from __future__ import annotations

import argparse
import os
import time

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.mla import MLA

PAGE = 256
PADDING_TEXT = (
    "The quick brown fox jumps over the lazy dog near the old wooden bridge "
    "where the river bends sharply to the south before winding through the "
    "valley. Birds call from the canopy and the morning mist slowly lifts "
    "off the water as the sun climbs above the eastern ridge. "
)


def _load_natural_corpus() -> str:
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    return "\n\n".join(t for t in ds["text"] if t.strip())


def parse_reserve(raw: str):
    if "," in raw:
        return [float(x) for x in raw.split(",")]
    return float(raw)


def round_page(n: int) -> int:
    return ((n + PAGE - 1) // PAGE) * PAGE


def build_input_ids(tokenizer, model, target_len: int, natural_text: bool):
    if natural_text:
        corpus = _load_natural_corpus()
        ids_corpus = tokenizer.encode(corpus, encode_special_tokens=True)[0]
        if ids_corpus.numel() >= target_len:
            return ids_corpus[:target_len].unsqueeze(0).contiguous()
        need = target_len - ids_corpus.numel()
        pad = tokenizer.encode(PADDING_TEXT, encode_special_tokens=True)[0]
        ext = pad.repeat(1 + need // pad.numel())[:need]
        return torch.cat([ids_corpus, ext]).unsqueeze(0).contiguous()
    reps = max(4, (target_len // 40) + 8)
    body = (PADDING_TEXT * reps).strip()
    chat = model.default_chat_prompt(
        "Read the following passage carefully, then continue it in the same "
        "style.\n\n" + body,
        None,
    )
    ids = tokenizer.encode(chat, encode_special_tokens=True)
    if ids.shape[1] >= target_len:
        ids = ids[:, :target_len]
    else:
        pad = tokenizer.encode(PADDING_TEXT, encode_special_tokens=True)[0]
        need = target_len - ids.shape[1]
        ext = pad.repeat(1 + need // pad.numel())[:need].unsqueeze(0)
        ids = torch.cat([ids, ext], dim=1)
    return ids.contiguous()


def sm120(dev: torch.device) -> bool:
    if dev is None or dev.type != "cuda":
        return False
    cap = torch.cuda.get_device_capability(dev)
    return (cap[0] * 10 + cap[1]) >= 120


def set_sparse_config(mlas, sparse: bool) -> None:
    os.environ["GLM_DSA_SPARSE"] = "1" if sparse else "0"
    extend_on = os.environ.get("GLM_MLA_B12X_EXTEND", "0") == "1"
    for m in mlas:
        m._b12x_latent_wanted = bool(sparse) and sm120(m.device)
        m._b12x_extend_wanted = bool(sparse) and extend_on and sm120(m.device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", required=True)
    ap.add_argument("--mtp_model_dir", type=str, default=None)
    ap.add_argument("--length", type=int, default=32768)
    ap.add_argument("--n_warm", type=int, default=4)
    ap.add_argument("--n_meas", type=int, default=48)
    ap.add_argument("--num_draft_tokens", type=int, default=3)
    ap.add_argument("--max_chunk", type=int, default=2048)
    ap.add_argument("--reserve", type=str, default="4,4,1,0.5,0.5,0.5,0.5,0.5")
    ap.add_argument("--placement_yaml", type=str, default=None)
    ap.add_argument("--tensor_p", action="store_true")
    ap.add_argument("--natural_text", action="store_true")
    args = ap.parse_args()

    reserve_per_device = parse_reserve(args.reserve)
    cache_size = round_page(
        args.length + args.n_warm + args.n_meas + args.num_draft_tokens + PAGE * 2
    )

    print("=" * 80)
    print(f"model_dir : {args.model_dir}")
    print(f"mtp_dir   : {args.mtp_model_dir}")
    print(f"visible   : {torch.cuda.device_count()} GPU(s)")
    for i in range(torch.cuda.device_count()):
        print(f"            cuda:{i} = {torch.cuda.get_device_name(i)}")
    print(
        f"length={args.length} n_warm/n_meas={args.n_warm}/{args.n_meas} "
        f"depth={args.num_draft_tokens} cache_size={cache_size}"
    )
    print("=" * 80)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=cache_size, layer_type=CacheLayer_fp16)

    t0 = time.time()
    model.load(
        progressbar=True,
        autosplit_no_forward=True,
        reserve_per_device=reserve_per_device,
        segment_topology_yaml=args.placement_yaml,
        tensor_p=args.tensor_p,
    )
    print(f"\n[load] target in {time.time() - t0:.1f}s; devices={model.active_devices}")

    draft_config = Config.from_directory(args.mtp_model_dir) \
        if args.mtp_model_dir else config
    if "mtp" not in draft_config.model_classes:
        raise RuntimeError("Model config does not expose an MTP component")
    draft_model = Model.from_config(draft_config, component="mtp")
    draft_cache = Cache(draft_model, max_num_tokens=cache_size, layer_type=CacheLayer_fp16)
    t0 = time.time()
    draft_model.load(device=torch.device("cuda:0"), progressbar=True)
    print(f"[load] draft MTP head in {time.time() - t0:.1f}s on cuda:0")

    tokenizer = Tokenizer.from_config(config)
    mlas = [m for m in model if isinstance(m, MLA)]
    set_sparse_config(mlas, True)
    print(f"[mla] layers={len(mlas)} b12x_capable={sum(m._b12x_latent_wanted for m in mlas)}")

    input_ids = build_input_ids(tokenizer, model, args.length, args.natural_text)
    print(f"[prompt] {input_ids.shape[1]} tokens")

    total_new = args.n_warm + args.n_meas
    gen = Generator(
        model=model,
        cache=cache,
        tokenizer=tokenizer,
        max_chunk_size=args.max_chunk,
        draft_model=draft_model,
        draft_cache=draft_cache,
        num_draft_tokens=args.num_draft_tokens,
    )
    job = Job(input_ids=input_ids, max_new_tokens=total_new, sampler=GreedySampler())
    gen.enqueue(job)

    gen_ids: list[int] = []
    n_decoded = 0
    eos_result = None
    profiling = False
    window_walls: list[float] = []
    t_start = time.perf_counter()
    try:
        while gen.num_remaining_jobs():
            if profiling:
                torch.cuda.nvtx.range_push("decode_tok")
            it0 = time.perf_counter()
            results = gen.iterate()
            dt = time.perf_counter() - it0
            if profiling:
                torch.cuda.nvtx.range_pop()
                window_walls.append(dt)
            for result in results:
                if result.get("stage") != "streaming":
                    continue
                ids = result.get("token_ids")
                if ids is not None:
                    gen_ids.extend(ids.reshape(-1).tolist())
                    n_decoded += ids.shape[-1]
                if result.get("eos"):
                    eos_result = result
            if not profiling and n_decoded >= args.n_warm:
                # Warm tokens done: open the capture window for the rest.
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                torch.cuda.nvtx.range_push("decode")
                profiling = True
    finally:
        if profiling:
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()  # decode
            torch.cuda.cudart().cudaProfilerStop()

    wall = time.perf_counter() - t_start
    accepted = int(eos_result.get("accepted_draft_tokens", 0)) if eos_result else 0
    rejected = int(eos_result.get("rejected_draft_tokens", 0)) if eos_result else 0
    ttft = eos_result.get("time_prefill") if eos_result else None
    n_windows = len(window_walls)
    meas_tokens = n_decoded - args.n_warm
    mean_window = sum(window_walls) / n_windows * 1000.0 if n_windows else float("nan")
    text = tokenizer.decode(torch.tensor(gen_ids, dtype=torch.long)) if gen_ids else ""

    print("\n=== generation summary ===")
    print(f"TTFT={ttft:.1f}s  wall={wall:.1f}s  decoded={n_decoded}")
    print(
        f"measured windows={n_windows}  measured tokens={meas_tokens}  "
        f"mean iterate wall={mean_window:.2f} ms  "
        f"tok/s={meas_tokens / sum(window_walls) if window_walls else float('nan'):.2f}"
    )
    print(f"mtp: accepted={accepted} rejected={rejected}")
    print(
        f"gen: tokens={len(gen_ids)} unique={len(set(gen_ids))} "
        f"text={text[:160]!r}"
    )


if __name__ == "__main__":
    main()
