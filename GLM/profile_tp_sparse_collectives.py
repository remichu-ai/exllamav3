#!/usr/bin/env python
"""Profile steady-state sparse decode inside a segmented TP group."""
from __future__ import annotations

import argparse
import os
import time


PRODUCTION_ENV = {
    "GLM_BAD_P2P_CPU_BOUNCE_PAIRS": "0:2",
    "GLM_MLA_MODE": "latent",
    "GLM_MLA_B12X_LATENT": "1",
    "GLM_MLA_B12X_EXTEND": "1",
    "GLM_DSA_SPARSE": "1",
    "GLM_MLA_ABSORBED": "0",
    "GLM_B12X_DECODE_GRAPH": "1",
    "GLM_IDX_DECODE_GRAPH": "1",
    "GLM_IDX_SCORE_KERNEL": "0",
    "GLM_IDX_SCORE_GRAPH": "0",
    "GLM_IDX_TOPK_KERNEL": "0",
    "GLM_DECODE_SEGMENT_GRAPH": "0",
    "GLM_DSA_GATHER": "1",
    "GLM_DSA_GATHER_MIN_CTX": "32768",
    "GLM_DSA_GATHER_BOUNDS_CHECK": "1",
    "GLM_MLA_DECODE_EINSUM_FP16": "1",
    "GLM_MLA_DECODE_BMM": "1",
    "GLM_DSA_PREFILL_GATHER": "1",
    "GLM_IDX_PREFILL_QUERY_TILE": "512",
    "GLM_IDX_PREFILL_KEY_TILE": "8192",
    "GLM_MLA_LATENT_QSUB": "16",
    "EXL3_GEMV_BSZ1": "1",
    "EXL3_INT8_GEMV": "1",
    "GLM_IDX_RECONSTRUCT": "",
    "GLM_PREFILL_PIPELINE": "0",
    "GLM_PREFILL_PIPELINE_GRAPH": "0",
    "GLM_F9_NONSM120_TF32": "1",
    "GLM_MLA_SINGLE_SEQ_CONTIG_CACHE": "1",
    "EXL_TP_PROFILE": "1",
    "EXL_TP_MODULE_PROFILE": "1",
}
for key, value in PRODUCTION_ENV.items():
    os.environ.setdefault(key, value)

import torch

from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.model.model_tp_fn import (
    mp_module_profile_reset,
    mp_module_profile_summary,
    mp_tp_backend_profile_reset,
    mp_tp_backend_profile_summary,
)


MODEL = "/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1"
PLACEMENT = "GLM/glm5_2_placement_3bpw_tp2pp_8gpu_64k.yaml"
PAGE = 256
PADDING_TEXT = (
    "The quick brown fox jumps over the lazy dog near the old wooden bridge "
    "where the river bends sharply to the south before winding through the "
    "valley. Birds call from the canopy and the morning mist slowly lifts "
    "off the water as the sun climbs above the eastern ridge. "
)


def build_input_ids(tokenizer, model, target_len: int) -> torch.Tensor:
    reps = max(4, target_len // 40 + 8)
    chat = model.default_chat_prompt(
        "Read the following passage carefully, then continue it in the same style.\n\n"
        + (PADDING_TEXT * reps).strip(),
        None,
    )
    ids = tokenizer.encode(chat, encode_special_tokens=True)
    if ids.shape[1] >= target_len:
        return ids[:, :target_len].contiguous()
    pad = tokenizer.encode(PADDING_TEXT, encode_special_tokens=True)[0]
    need = target_len - ids.shape[1]
    ext = pad.repeat(1 + need // pad.numel())[:need].unsqueeze(0)
    return torch.cat([ids, ext], dim=1).contiguous()


def tp_contexts(model):
    get_contexts = getattr(model, "_segment_tp_contexts", None)
    if get_contexts is not None:
        return get_contexts() or []
    return [None] if getattr(model, "loaded_tp", False) else []


def dispatch_tp(model, fn):
    rows = []
    for context in tp_contexts(model):
        if context is not None:
            model._install_tp_context(context)
        rows.extend(model.tp_worker_dispatch_wait_multi(model.active_devices, fn, ()))
    return rows


def sync_all():
    for device in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device)


def max_repeat_run(ids: list[int]) -> int:
    best = current = 0
    previous = None
    for token in ids:
        current = current + 1 if token == previous else 1
        best = max(best, current)
        previous = token
    return best


def print_backend(rows, n_prof: int):
    print("\n=== TP NCCL collectives: steady-state decode window only ===")
    for row in rows:
        device = row.get("device")
        print(
            f"cuda:{device} rank:{row.get('rank')} all_reduce={row.get('ar_count', 0)} "
            f"barrier={row.get('bar_count', 0)} ar_ms={row.get('ar_ms', 0.0):.3f} "
            f"bar_ms={row.get('bar_ms', 0.0):.3f} "
            f"ar_ms/tok={row.get('ar_ms', 0.0) / max(1, n_prof):.4f}"
        )
        for item in row.get("ar_by_tag", []):
            print(
                f"  tag={item['tag']:<22} calls={item['count']:<5} "
                f"ms/tok={item['ms'] / max(1, n_prof):.4f} bytes={item['bytes']}"
            )
        for item in row.get("ar_by_shape", []):
            print(
                f"  shape={tuple(item['shape'])!s:<20} dtype={item['dtype']:<12} "
                f"calls={item['count']:<5} ms/tok={item['ms'] / max(1, n_prof):.4f}"
            )


def print_modules(rows, n_prof: int):
    print("\n=== TP worker modules: steady-state decode window only ===")
    for row in rows:
        total = row.get("total_decode_module_forward_ms", 0.0)
        print(
            f"cuda:{row.get('device')} rank:{row.get('rank')} "
            f"records={row.get('decode_record_count', 0)} "
            f"module_ms/tok={total / max(1, n_prof):.4f}"
        )
        for item in row.get("by_class_decode", []):
            print(
                f"  {item['category']:<16} {item['cls']:<20} calls={item['count']:<5} "
                f"ms/tok={item['ms'] / max(1, n_prof):.4f}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--warm", type=int, default=4)
    parser.add_argument("--prof", type=int, default=16)
    parser.add_argument("--max_chunk", type=int, default=2048)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--placement", default=PLACEMENT)
    args = parser.parse_args()

    reserve = [4.0, 4.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5]
    cache_size = ((args.ctx + 1 + args.warm + args.prof + PAGE - 1) // PAGE) * PAGE
    print(f"ctx={args.ctx} warm={args.warm} prof={args.prof} cache={cache_size}")
    for device in range(torch.cuda.device_count()):
        print(f"cuda:{device} = {torch.cuda.get_device_name(device)}")

    config = Config.from_directory(args.model)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=cache_size, layer_type=CacheLayer_fp16)
    load_start = time.perf_counter()
    model.load(
        progressbar=False,
        autosplit_no_forward=True,
        reserve_per_device=reserve,
        segment_topology_yaml=args.placement,
        tensor_p=True,
    )
    print(f"[load] {time.perf_counter() - load_start:.1f}s")
    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(tokenizer, model, args.ctx)

    generator = Generator(model=model, cache=cache, tokenizer=tokenizer, max_chunk_size=args.max_chunk)
    generator.enqueue(Job(
        input_ids=input_ids,
        max_new_tokens=1 + args.warm + args.prof,
        sampler=GreedySampler(),
    ))

    generated: list[int] = []
    streamed = 0
    ttft = None
    wall_start = None
    while generator.num_remaining_jobs():
        results = generator.iterate()
        for result in results:
            if result.get("time_prefill") is not None:
                ttft = result["time_prefill"]
            if result.get("stage") != "streaming":
                continue
            ids = result.get("token_ids")
            if ids is None:
                continue
            tokens = [int(token) for token in ids.reshape(-1).tolist()]
            generated.extend(tokens)
            streamed += len(tokens)
            if streamed == 1 + args.warm:
                sync_all()
                print("[profile reset] modules:", dispatch_tp(model, mp_module_profile_reset))
                print("[profile reset] backend:", dispatch_tp(model, mp_tp_backend_profile_reset))
                sync_all()
                wall_start = time.perf_counter()

    sync_all()
    wall = time.perf_counter() - wall_start if wall_start is not None else float("nan")
    n_prof = max(0, streamed - 1 - args.warm)
    prefill_tps = args.ctx / ttft if ttft else float("nan")
    decode_tps = n_prof / wall if n_prof and wall == wall else float("nan")
    text = tokenizer.decode(torch.tensor(generated, dtype=torch.long)).replace("\n", "\\n")[:160]
    print(
        f"[result] prefill={prefill_tps:.1f} tok/s TTFT={ttft * 1000:.0f} ms "
        f"profile_decode={decode_tps:.2f} tok/s n_prof={n_prof} wall={wall:.3f}s"
    )
    print(
        f"[gen] tokens={len(generated)} unique={len(set(generated))} "
        f"max_run={max_repeat_run(generated)} text={text!r}"
    )
    print_backend(dispatch_tp(model, mp_tp_backend_profile_summary), n_prof)
    print_modules(dispatch_tp(model, mp_module_profile_summary), n_prof)

    try:
        for module in model.modules:
            module.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
