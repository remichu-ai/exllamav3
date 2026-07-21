#!/usr/bin/env python
"""Load/warm a full GLM model with an oversized cache and report per-GPU VRAM.

The prompt is intentionally short. Cache tensors and the persistent b12x/indexer
sidecars are sized from ``--cache_tokens``, so a successful warm generation is a
fast capacity gate without spending hours prefilling the advertised context.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import yaml

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.cache.quant import CacheLayer_quant
from exllamav3.generator.sampler import GreedySampler
from exllamav3.loader import SafetensorsCollection, VariantSafetensorsCollection
from exllamav3.modules.mla import MLA
from GLM.bench_step3_decode_vs_ctx import build_input_ids, max_repeat_run


PAGE = 256


def apply_tensor_overrides(config: Config, path: str) -> None:
    with open(path) as file:
        composition = yaml.safe_load(file)
    sources = {source["id"]: source["model_dir"] for source in composition["sources"]}
    collections: dict[str, list[str]] = {}
    for override in composition["overrides"]:
        directory = sources[override["source"]]
        collections.setdefault(directory, []).append(override["key"])
    variant = VariantSafetensorsCollection(config.stc)
    for directory, keys in collections.items():
        variant.add_stc(keys, SafetensorsCollection(directory))
    config.stc = variant


def parse_reserve(raw: str) -> float | list[float]:
    if "," not in raw:
        return float(raw)
    return [float(value) for value in raw.split(",")]


def memory_snapshot(label: str) -> list[dict]:
    rows = []
    for device in range(torch.cuda.device_count()):
        with torch.cuda.device(device):
            torch.cuda.synchronize(device)
            free, total = torch.cuda.mem_get_info(device)
        row = {
            "device": device,
            "name": torch.cuda.get_device_name(device),
            "free_gib": free / 1024**3,
            "allocated_gib": torch.cuda.memory_allocated(device) / 1024**3,
            "reserved_gib": torch.cuda.memory_reserved(device) / 1024**3,
            "total_gib": total / 1024**3,
        }
        rows.append(row)
        print(
            f"[vram {label}] cuda:{device} free={row['free_gib']:.3f}GiB "
            f"allocated={row['allocated_gib']:.3f}GiB "
            f"reserved={row['reserved_gib']:.3f}GiB total={row['total_gib']:.3f}GiB"
        )
    return rows


def measure_warm(
    model,
    tokenizer,
    cache,
    input_ids: torch.Tensor,
    n_warm: int,
    n_meas: int,
    max_chunk: int,
) -> tuple[float, float, float, int, list[int]]:
    """Short quality/timing gate without changing the model's configured path."""
    torch.cuda.empty_cache()
    gen = Generator(
        model=model,
        cache=cache,
        tokenizer=tokenizer,
        max_chunk_size=max_chunk,
    )
    job = Job(
        input_ids=input_ids,
        max_new_tokens=n_warm + n_meas,
        sampler=GreedySampler(),
    )
    gen.enqueue(job)
    timed = []
    gen_ids = []
    eos_result = None
    while gen.num_remaining_jobs():
        start = time.perf_counter()
        results = gen.iterate()
        elapsed = time.perf_counter() - start
        iteration_ids = []
        for result in results:
            if result.get("stage") != "streaming":
                continue
            token_ids = result.get("token_ids")
            if token_ids is not None:
                iteration_ids.extend(token_ids.reshape(-1).tolist())
            if result.get("eos"):
                eos_result = result
        previous = len(gen_ids)
        gen_ids.extend(iteration_ids)
        if iteration_ids and previous >= n_warm:
            timed.extend([elapsed / len(iteration_ids)] * len(iteration_ids))
    mean_decode_s = sum(timed) / len(timed) if timed else float("nan")
    decode_tps = 1.0 / mean_decode_s if mean_decode_s == mean_decode_s else float("nan")
    ttft_s = eos_result.get("time_prefill") if eos_result else None
    ttft_ms = ttft_s * 1000.0 if ttft_s is not None else float("nan")
    prefill_tps = input_ids.shape[1] / ttft_s if ttft_s and ttft_s > 0 else float("nan")
    return prefill_tps, decode_tps, ttft_ms, len(timed), gen_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model_dir", required=True)
    parser.add_argument("--override", help="Tensor-source composition YAML")
    parser.add_argument("--placement_yaml", required=True)
    parser.add_argument("--cache_tokens", type=int, required=True)
    parser.add_argument("--cache_quant", choices=("q8", "fp16"), default="q8")
    parser.add_argument("--reserve", default="4,4,1,0.5,0.5,0.5,0.5,0.5")
    parser.add_argument("--max_chunk", type=int, default=1024)
    parser.add_argument("--prompt_tokens", type=int, default=256)
    parser.add_argument("--n_warm", type=int, default=2)
    parser.add_argument("--n_meas", type=int, default=8)
    parser.add_argument("--result_json")
    args = parser.parse_args()

    if args.cache_tokens % PAGE:
        parser.error(f"--cache_tokens must be a multiple of {PAGE}")
    if args.prompt_tokens + args.n_warm + args.n_meas > args.cache_tokens:
        parser.error("prompt plus generated tokens exceed cache capacity")

    reserve = parse_reserve(args.reserve)
    print("=" * 88)
    print(f"model       : {args.model_dir}")
    print(f"override    : {args.override or 'none'}")
    print(f"placement   : {args.placement_yaml}")
    print(f"cache       : {args.cache_tokens} tokens / {args.cache_quant}")
    print(f"reserve     : {reserve}")
    print(
        f"warm prompt : {args.prompt_tokens} tokens; chunk={args.max_chunk}; "
        f"decode warm/meas={args.n_warm}/{args.n_meas}"
    )
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    for device in range(torch.cuda.device_count()):
        print(f"  cuda:{device}: {torch.cuda.get_device_name(device)}")
    print("=" * 88, flush=True)

    config = Config.from_directory(args.model_dir)
    if args.override:
        apply_tensor_overrides(config, args.override)
    model = Model.from_config(config)
    cache_type = CacheLayer_fp16
    cache_kwargs = {}
    if args.cache_quant == "q8":
        os.environ.setdefault("GLM_MLA_CACHE_QUANT_BACKEND", "q8")
        cache_type = CacheLayer_quant
        cache_kwargs = {"k_bits": 8, "v_bits": 8}
    cache = Cache(
        model,
        max_num_tokens=args.cache_tokens,
        max_batch_size=1,
        layer_type=cache_type,
        **cache_kwargs,
    )

    load_start = time.perf_counter()
    model.load(
        progressbar=True,
        autosplit_no_forward=True,
        reserve_per_device=reserve,
        segment_topology_yaml=args.placement_yaml,
        tensor_p=True,
        tp_backend="native",
        max_chunk_size=args.max_chunk,
    )
    load_s = time.perf_counter() - load_start
    print(f"[load] PASS in {load_s:.1f}s", flush=True)
    after_load = memory_snapshot("after_load")

    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(tokenizer, model, args.prompt_tokens)
    mlas = [module for module in model if isinstance(module, MLA)]
    print(
        f"[mla] layers={len(mlas)} "
        f"b12x_latent={sum(module._b12x_latent_wanted for module in mlas)} "
        f"b12x_extend={sum(module._b12x_extend_wanted for module in mlas)}"
    )
    prefill_tps, decode_tps, ttft_ms, n_timed, gen_ids = measure_warm(
        model,
        tokenizer,
        cache,
        input_ids,
        args.n_warm,
        args.n_meas,
        args.max_chunk,
    )
    unique = len(set(gen_ids))
    max_run = max_repeat_run(gen_ids)
    generation = tokenizer.decode(torch.tensor(gen_ids, dtype=torch.long))
    print(
        f"[warm] PASS prefill={prefill_tps:.2f} tok/s TTFT={ttft_ms:.1f}ms "
        f"decode={decode_tps:.2f} tok/s n_timed={n_timed}"
    )
    print(
        f"[quality] tokens={len(gen_ids)} unique={unique} max_run={max_run} "
        f"text={generation!r}"
    )
    after_warm = memory_snapshot("after_warm")

    artifact = {
        "status": "pass",
        "model": args.model_dir,
        "override": args.override,
        "placement": args.placement_yaml,
        "cache_tokens": args.cache_tokens,
        "cache_quant": args.cache_quant,
        "reserve_gib": reserve,
        "max_chunk": args.max_chunk,
        "prompt_tokens": args.prompt_tokens,
        "n_warm": args.n_warm,
        "n_meas": args.n_meas,
        "load_s": load_s,
        "prefill_tok_s": prefill_tps,
        "ttft_ms": ttft_ms,
        "decode_tok_s": decode_tps,
        "n_timed": n_timed,
        "generation": {
            "tokens": gen_ids,
            "unique": unique,
            "max_run": max_run,
            "text": generation,
        },
        "vram_after_load": after_load,
        "vram_after_warm": after_warm,
    }
    if args.result_json:
        path = Path(args.result_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(artifact, indent=2, sort_keys=True))
        print(f"[result] saved {path}")

    model.unload()


if __name__ == "__main__":
    main()
