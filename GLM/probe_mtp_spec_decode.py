#!/usr/bin/env python
"""
GLM-5.2 MTP speculative-decode probe.

Loads the patched GLM MTP component (model.layers.78) from the same quant dir as
the target model, runs greedy baseline generation and depth-1 MTP speculative
generation on the same prompt, then checks token identity. This is a correctness
probe first; use the normal fast-iterate benchmark for promoted speed numbers.
"""
from __future__ import annotations

import argparse
import os
import time

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.sampler import GreedySampler
from exllamav3.util.tensor import g_tensor_cache

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
PAGE = 256
PROMPT = (
    "Write a concise technical note about why speculative decoding preserves "
    "greedy output when every drafted token is verified by the target model."
)


def parse_reserve(raw: str) -> float | list[float]:
    if "," in raw:
        return [float(x) for x in raw.split(",")]
    return float(raw)


def cache_size_for(prompt_len: int, max_new_tokens: int, num_draft_tokens: int) -> int:
    needed = prompt_len + max_new_tokens + num_draft_tokens + 2
    return ((needed + PAGE - 1) // PAGE) * PAGE


def build_input_ids(model: Model, tokenizer: Tokenizer, prompt: str) -> torch.Tensor:
    text = model.default_chat_prompt(prompt, None)
    return tokenizer.encode(text, encode_special_tokens=True).contiguous()


def reset_glm_runtime_state(model: Model) -> None:
    g_tensor_cache.drop_all()
    for name in list(vars(model)):
        if (
            name.startswith("_prefill_graph_seg_") or
            name.startswith("_ls_graph_")
        ):
            delattr(model, name)
    for module in model:
        begin_sequence = getattr(module, "_glm_begin_sequence", None)
        if begin_sequence is not None:
            begin_sequence()
        if hasattr(module, "_latent_contig_cache"):
            module._latent_contig_cache = None
            module._latent_contig_cache_capacity_tokens = 0
        for name in (
            "_b12x_cache",
            "_b12x_static_q",
            "_b12x_static_active",
            "_b12x_graph",
            "_b12x_graph_pv",
            "_idx_graph",
            "_idx_static_x",
            "_idx_static_qr",
            "_idx_static_pos",
            "_idx_out_q",
            "_idx_out_k",
            "_idx_out_wp",
            "_idx_score_out",
            "_idx_score_tdev",
            "_idx_score_graph",
            "_decode_graph_T",
            "_latent_graph_idx",
            "_prefill_graph_cs",
        ):
            if hasattr(module, name):
                setattr(module, name, None)
        if hasattr(module, "_segment_graph_active"):
            module._segment_graph_active = False
        if hasattr(module, "_prefill_graph_active"):
            module._prefill_graph_active = False
        if hasattr(module, "_idx_tail_graphs"):
            module._idx_tail_graphs = {}
        if hasattr(module, "_idx_tail_outs"):
            module._idx_tail_outs = {}


def run_generation(
    model: Model,
    cache: Cache,
    tokenizer: Tokenizer,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    max_chunk: int,
    draft_model: Model | None = None,
    draft_cache: Cache | None = None,
    num_draft_tokens: int | None = None,
) -> dict:
    generator = Generator(
        model=model,
        cache=cache,
        tokenizer=tokenizer,
        max_chunk_size=max_chunk,
        draft_model=draft_model,
        draft_cache=draft_cache,
        num_draft_tokens=num_draft_tokens,
    )
    job = Job(
        input_ids=input_ids.clone(),
        max_new_tokens=max_new_tokens,
        stop_conditions=model.config.eos_token_id_list,
        sampler=GreedySampler(),
    )
    generator.enqueue(job)

    ids: list[int] = []
    final = {}
    started = time.perf_counter()
    while generator.num_remaining_jobs():
        for result in generator.iterate():
            if result.get("stage") == "streaming" and result.get("token_ids") is not None:
                ids.extend(result["token_ids"].reshape(-1).tolist())
            if result.get("eos"):
                final = result
    elapsed = time.perf_counter() - started
    final = dict(final)
    final["generated_ids"] = ids
    final["wall_time"] = elapsed
    return final


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--max_new_tokens", type=int, default=48)
    ap.add_argument("--max_chunk", type=int, default=2048)
    ap.add_argument("--num_draft_tokens", type=int, default=1)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", default="GLM/glm5_2_placement_5gpu_f7_tensorp.yaml")
    ap.add_argument("--tensor_p", action="store_true")
    ap.add_argument("--draft_device", default="cuda:0")
    ap.add_argument("--skip_baseline", action="store_true")
    ap.add_argument("--active_mtp", action="store_true", help="Temporarily disable mtp_force_reject for active speculative MTP testing")
    ap.add_argument("--draft_only_verify", action="store_true", help="Use the guarded draft-only verifier path")
    ap.add_argument("--defer_draft_cache_alloc", action="store_true", help="Allocate the draft cache after target and draft model load")
    ap.add_argument("--target_only", action="store_true", help="Run only a fresh target-greedy baseline and exit")
    args = ap.parse_args()

    reserve_per_device = parse_reserve(args.reserve)

    print("=" * 74)
    print("GLM-5.2 MTP speculative-decode probe")
    print("=" * 74)
    print(f"model      : {args.model_dir}")
    print(f"reserve    : {reserve_per_device}")
    print(f"placement  : {args.placement_yaml}")
    print(f"tensor_p   : {args.tensor_p}")
    print(f"draft dev  : {args.draft_device}")
    print(f"draft toks : {args.num_draft_tokens}")
    print(f"active mtp : {args.active_mtp}")
    print(f"draft verify: {args.draft_only_verify}")
    print(f"target only : {args.target_only}")
    print(f"visible    : {torch.cuda.device_count()} GPU(s)")
    for i in range(torch.cuda.device_count()):
        print(f"             cuda:{i} = {torch.cuda.get_device_name(i)}")

    config = Config.from_directory(args.model_dir)
    if "mtp" not in config.model_classes:
        raise RuntimeError("This config does not expose an MTP component")

    model = Model.from_config(config)
    draft_model = Model.from_config(config, component="mtp")
    if args.active_mtp and args.draft_only_verify:
        raise ValueError("--active_mtp and --draft_only_verify are mutually exclusive")
    if args.active_mtp:
        draft_model.caps["mtp_force_reject"] = False
    if args.draft_only_verify:
        os.environ["GLM_MTP_DRAFT_ONLY_VERIFY"] = "1"
    force_reject_target_only = (
        draft_model.caps.get("mtp_force_reject", False) and
        not args.active_mtp and
        not args.draft_only_verify
    )
    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(model, tokenizer, args.prompt)
    cache_tokens = max(
        cache_size_for(input_ids.shape[1], args.max_new_tokens, args.num_draft_tokens),
        ((args.max_chunk + PAGE - 1) // PAGE) * PAGE,
    )
    print(f"prompt toks: {input_ids.shape[1]}")
    print(f"cache toks : {cache_tokens}")

    baseline_cache = Cache(
        model,
        max_num_tokens=cache_tokens,
        layer_type=CacheLayer_fp16,
        max_history=args.num_draft_tokens,
        max_batch_size=1,
    )
    mtp_cache = Cache(
        model,
        max_num_tokens=cache_tokens,
        layer_type=CacheLayer_fp16,
        max_history=args.num_draft_tokens,
        max_batch_size=1,
    )
    draft_cache = None
    if not args.defer_draft_cache_alloc and not force_reject_target_only:
        draft_cache = Cache(
            draft_model,
            max_num_tokens=cache_tokens,
            layer_type=CacheLayer_fp16,
            max_batch_size=1,
        )

    t0 = time.perf_counter()
    model.load(
        progressbar=True,
        autosplit_no_forward=True,
        max_chunk_size=args.max_chunk,
        reserve_per_device=reserve_per_device,
        segment_topology_yaml=args.placement_yaml,
        tensor_p=args.tensor_p,
    )
    print(f"\n[target load] {time.perf_counter() - t0:.1f}s; devices={model.active_devices}")

    if args.target_only:
        print("\n--- target-only greedy ---")
        reset_glm_runtime_state(model)
        baseline_max_new_tokens = max(1, args.max_new_tokens - args.num_draft_tokens)
        baseline = run_generation(
            model,
            baseline_cache,
            tokenizer,
            input_ids,
            baseline_max_new_tokens,
            args.max_chunk,
        )
        print(
            f"target  : tokens={len(baseline['generated_ids'])} "
            f"prefill={baseline.get('time_prefill', float('nan')):.3f}s "
            f"decode={baseline.get('new_tokens', 0) / baseline.get('time_generate', float('nan')):.2f} tok/s"
        )
        print(f"target_full={baseline['generated_ids']}")
        return

    t0 = time.perf_counter()
    draft_model.load(device=torch.device(args.draft_device), progressbar=True)
    print(f"\n[draft load] {time.perf_counter() - t0:.1f}s; devices={draft_model.active_devices}")
    if draft_cache is None and not force_reject_target_only:
        draft_cache = Cache(
            draft_model,
            max_num_tokens=cache_tokens,
            layer_type=CacheLayer_fp16,
            max_batch_size=1,
        )
        print("[draft cache] allocated after model load")
    elif force_reject_target_only:
        print("[draft cache] skipped for force-reject target-only MTP")

    baseline = None
    if not args.skip_baseline:
        print("\n--- baseline greedy ---")
        reset_glm_runtime_state(model)
        baseline_max_new_tokens = max(1, args.max_new_tokens - args.num_draft_tokens)
        baseline = run_generation(
            model,
            baseline_cache,
            tokenizer,
            input_ids,
            baseline_max_new_tokens,
            args.max_chunk,
        )
        print(
            f"baseline: tokens={len(baseline['generated_ids'])} "
            f"prefill={baseline.get('time_prefill', float('nan')):.3f}s "
            f"decode={baseline.get('new_tokens', 0) / baseline.get('time_generate', float('nan')):.2f} tok/s"
        )
        print(f"baseline_full={baseline['generated_ids']}")

    print("\n--- mtp greedy ---")
    reset_glm_runtime_state(model)
    reset_glm_runtime_state(draft_model)
    mtp = run_generation(
        model,
        mtp_cache,
        tokenizer,
        input_ids,
        args.max_new_tokens,
        args.max_chunk,
        draft_model=draft_model,
        draft_cache=draft_cache,
        num_draft_tokens=args.num_draft_tokens,
    )

    accepted = int(mtp.get("accepted_draft_tokens", 0))
    rejected = int(mtp.get("rejected_draft_tokens", 0))
    total_draft = accepted + rejected
    acc_rate = accepted / total_draft if total_draft else 0.0
    mtp_tps = mtp.get("new_tokens", 0) / mtp.get("time_generate", float("nan"))
    print(
        f"mtp     : tokens={len(mtp['generated_ids'])} "
        f"prefill={mtp.get('time_prefill', float('nan')):.3f}s "
        f"decode={mtp_tps:.2f} tok/s accepted={accepted} "
        f"rejected={rejected} acc_rate={acc_rate:.3f}"
    )
    print(f"mtp_full={mtp['generated_ids']}")

    if baseline is not None:
        a = baseline["generated_ids"]
        b = mtp["generated_ids"]
        n = min(len(a), len(b))
        div = next((i for i in range(n) if a[i] != b[i]), None)
        if div is None and len(a) != len(b):
            div = n
        if div is None:
            print("[compare] token-identical")
        else:
            print(f"[compare] diverged_at={div} baseline={a[div:div + 8]} mtp={b[div:div + 8]}")
            print(f"[compare] baseline_full={a}")
            print(f"[compare] mtp_full={b}")
            raise SystemExit(2)


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
