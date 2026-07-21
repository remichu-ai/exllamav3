#!/usr/bin/env python
"""Compare BF16 and EXL3 DFlash drafts on identical captured target states."""
from __future__ import annotations

import argparse
import time

import torch

from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.modules.arch_specific.dflash import dflash_target_uses_tp_dispatch
from exllamav3.util import cuda_sync_active

from GLM.bench_dflash_verify_window import (
    DFLASH_EXPORT_LAYERS,
    _rewind_glm,
    _verify_params,
    build_input_ids,
    parse_reserve,
    round_page,
)


TARGET = "/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3.0bpw-idx6.0-mul1"
BF16_DRAFT = "/home/remichu/gallama/models/GLM-5.2-FP8-DFlash"
EXL3_DRAFT = "/mnt/nvme2n1/gallama2/models/GLM-5.2-DFlash-exl3-4.0bpw-mul1"


def _load_model(path, component=None):
    config = Config.from_directory(path)
    return Model.from_config(config, component=component) if component else Model.from_config(config)


def _draft_logits(target, draft, draft_cache, block_table, cache_position, current_id):
    params = {
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "cache": draft_cache,
        "cache_seqlens": torch.tensor([cache_position], dtype=torch.int32),
    }
    state = draft.forward(input_ids=current_id, params=params)
    if dflash_target_uses_tp_dispatch(target):
        raise RuntimeError("probe requires a non-TP target epilog")
    lm_head = target.modules[target.logit_layer_idx]
    logits = lm_head.forward(lm_head.prepare_for_device(state, params), params)
    return logits[:, 1:].detach().float().cpu()


def _acceptance(target, target_cache, block_table, cache_position, current_id, draft_ids):
    window_size = draft_ids.shape[-1] + 1
    window_ids = torch.cat((current_id, draft_ids), dim=-1)
    params = _verify_params(
        target_cache,
        block_table,
        cache_position,
        window_size,
        DFLASH_EXPORT_LAYERS,
    )
    logits = target.forward(input_ids=window_ids, params=params)
    cuda_sync_active()
    target_ids = logits[:, :-1].argmax(dim=-1).cpu()
    accepted = 0
    for idx in range(draft_ids.shape[-1]):
        if int(target_ids[0, idx]) != int(draft_ids[0, idx]):
            break
        accepted += 1
    _rewind_glm(target, window_size)
    return accepted, target_ids.reshape(-1).tolist()


def _summarize_draft(label, logits, topk, target, target_cache, block_table,
                     cache_position, current_id):
    draft_ids = logits.argmax(dim=-1).to(dtype=torch.long)
    top = logits.topk(topk, dim=-1).indices
    print(f"[{label}] draft_ids={draft_ids.reshape(-1).tolist()}")
    results = {}
    for num_drafts in (3, min(15, draft_ids.shape[-1])):
        if num_drafts in results:
            continue
        accepted, target_ids = _acceptance(
            target,
            target_cache,
            block_table,
            cache_position,
            current_id,
            draft_ids[:, :num_drafts],
        )
        results[num_drafts] = accepted
        print(
            f"[{label} D{num_drafts}] accepted={accepted}/{num_drafts} "
            f"emitted_T={accepted + 1} target_ids={target_ids}"
        )
    return draft_ids, top, results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default=TARGET)
    parser.add_argument("--bf16_draft", default=BF16_DRAFT)
    parser.add_argument("--exl3_draft", default=EXL3_DRAFT)
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--max_chunk", type=int, default=2048)
    parser.add_argument("--topk", type=int, default=16)
    parser.add_argument("--reserve", default="8,8,2,1,1,1,1,1")
    parser.add_argument("--placement_yaml", default="GLM/glm5_2_placement_8gpu_3bpw_balanced.yaml")
    parser.add_argument("--tensor_p", action="store_true")
    parser.add_argument("--natural_text", action="store_true")
    args = parser.parse_args()

    cache_size = round_page(args.length + 512)
    reserve = parse_reserve(args.reserve)
    print(
        f"target={args.target}\nbf16_draft={args.bf16_draft}\n"
        f"exl3_draft={args.exl3_draft}\nlength={args.length} cache={cache_size} "
        f"chunk={args.max_chunk} topk={args.topk}"
    )

    target_config = Config.from_directory(args.target)
    target = Model.from_config(target_config)
    target_cache = Cache(target, max_num_tokens=cache_size, layer_type=CacheLayer_fp16)
    load_start = time.perf_counter()
    target.load(
        progressbar=True,
        autosplit_no_forward=True,
        reserve_per_device=reserve,
        segment_topology_yaml=args.placement_yaml,
        tensor_p=args.tensor_p,
    )
    print(f"[load target] {time.perf_counter() - load_start:.1f}s devices={target.active_devices}")
    tokenizer = Tokenizer.from_config(target_config)
    input_ids = build_input_ids(tokenizer, target, args.length, args.natural_text)

    bf16 = _load_model(args.bf16_draft)
    bf16_cache = Cache(bf16, max_num_tokens=cache_size, layer_type=CacheLayer_fp16)
    load_start = time.perf_counter()
    bf16.load(device=torch.device("cuda:0"), progressbar=True)
    print(f"[load bf16 draft] {time.perf_counter() - load_start:.1f}s")

    generator = Generator(
        model=target,
        cache=target_cache,
        tokenizer=tokenizer,
        max_chunk_size=args.max_chunk,
        draft_model=bf16,
        draft_cache=bf16_cache,
        num_draft_tokens=15,
    )
    captures = []
    original_update = bf16.update_kv_from_target

    def capture_update(target_hidden, cache, params, lengths=None):
        captures.append({
            "hidden": [tensor.detach().half().cpu().clone() for tensor in target_hidden],
            "cache_seqlens": params["cache_seqlens"].clone(),
        })
        return original_update(target_hidden, cache, params, lengths)

    bf16.update_kv_from_target = capture_update
    generator.enqueue(
        Job(
            input_ids=input_ids,
            max_new_tokens=32,
            sampler=GreedySampler(),
            use_prompt_cache=False,
        )
    )
    generator.iterate_start_jobs([])
    job = generator.active_jobs[0]
    cuda_sync_active()
    prefill_start = time.perf_counter()
    while not job.is_prefill_done():
        job.prefill([])
    cuda_sync_active()
    prefill_s = time.perf_counter() - prefill_start
    seq = job.sequences[0]
    block_table = seq.block_index_tensor
    cache_position = int(seq.kv_position)
    current_id = input_ids[:, -1:].contiguous()
    print(
        f"[prefill] cached={cache_position} wall={prefill_s:.3f}s "
        f"tok_s={cache_position / prefill_s:.1f} captured_chunks={len(captures)}"
    )

    bf16_logits = _draft_logits(
        target, bf16, bf16_cache, block_table, cache_position, current_id
    )
    bf16_ids, bf16_top, bf16_accept = _summarize_draft(
        "bf16", bf16_logits, args.topk, target, target_cache,
        block_table, cache_position, current_id
    )

    bf16.update_kv_from_target = original_update
    generator.draft_model = None
    generator.draft_cache = None
    bf16.unload()
    del bf16_cache
    del bf16
    torch.cuda.empty_cache()

    exl3 = _load_model(args.exl3_draft)
    exl3.attach_to(target)
    exl3_cache = Cache(exl3, max_num_tokens=cache_size, layer_type=CacheLayer_fp16)
    load_start = time.perf_counter()
    exl3.load(device=torch.device("cuda:0"), progressbar=True)
    print(f"[load exl3 draft] {time.perf_counter() - load_start:.1f}s")
    for capture in captures:
        exl3.update_kv_from_target(
            target_hidden=capture["hidden"],
            cache=exl3_cache,
            params={
                "block_table": block_table,
                "cache_seqlens": capture["cache_seqlens"],
            },
        )

    exl3_logits = _draft_logits(
        target, exl3, exl3_cache, block_table, cache_position, current_id
    )
    exl3_ids, exl3_top, exl3_accept = _summarize_draft(
        "exl3", exl3_logits, args.topk, target, target_cache,
        block_table, cache_position, current_id
    )

    token_agree = (bf16_ids == exl3_ids).float().mean().item()
    overlaps = []
    for row in range(min(bf16_top.shape[1], exl3_top.shape[1])):
        overlaps.append(len(set(bf16_top[0, row].tolist()) & set(exl3_top[0, row].tolist())))
    print(
        f"[quant_compare] top1_agree={token_agree:.3f} "
        f"top{args.topk}_mean={sum(overlaps) / len(overlaps):.2f}/{args.topk} "
        f"min={min(overlaps)}/{args.topk} overlaps={overlaps}"
    )
    print(f"[accept_compare] bf16={bf16_accept} exl3={exl3_accept}")


if __name__ == "__main__":
    main()
