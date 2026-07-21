#!/usr/bin/env python
"""
Replay the GLM MTP draft-only verifier target-call pattern without loading MTP.

This isolates whether repeated single-token ``glm_target_verify=True`` calls are
target-identical after interleaving with normal decode calls. The replay feeds
the known-good greedy token sequence from a prior failed runtime probe, so the
target cache sees the same accepted prefix even if a verifier call predicts a
different next token.
"""
from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3.architecture.glm5_moe_dsa_mtp import GlmMoeDsaMTPModel  # noqa: F401
from exllamav3 import Config, Model, Cache, Tokenizer
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.minimax_m3_env import apply_minimax_m3_env_params
from exllamav3.util.tensor import g_tensor_cache

FULL_QUANT = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0"
PAGE = 256
PROMPT = (
    "Write a concise technical note about why speculative decoding preserves "
    "greedy output when every drafted token is verified by the target model."
)

# From GLM/logs/glm_mtp_draftonly_cpuargmax_debug40_20260706.log
BASELINE_CPUARGMAX_DEBUG40 = [
    14364, 26582, 7036, 25, 10951, 22105, 3714, 3700, 323, 13523, 9310,
    90184, 271, 334, 1972, 66475, 10951, 22105, 46826, 14168, 973, 444,
    10989, 44120, 553, 57504, 5248, 11206, 1667, 264, 9152, 9955, 1614,
    323, 68361, 1105, 304, 15267,
]

# Mode used by the same failed run through the first divergence:
# N = normal target decode, V = single-token target verifier decode.
DEFAULT_PATTERN = "NNNNNVNVNVNVNV"
DRAFT_SETUP_ORDER = {
    "none": 0,
    "construct": 1,
    "load": 2,
    "attach": 3,
    "verifier_params": 4,
}
ENV_KEYS_TO_LOG = (
    "CUDA_VISIBLE_DEVICES",
    "GLM_BAD_P2P_CPU_BOUNCE_PAIRS",
    "GLM_MLA_MODE",
    "GLM_MLA_B12X_LATENT",
    "GLM_MLA_B12X_EXTEND",
    "GLM_DSA_SPARSE",
    "GLM_MLA_ABSORBED",
    "GLM_B12X_DECODE_GRAPH",
    "GLM_IDX_DECODE_GRAPH",
    "GLM_IDX_SCORE_KERNEL",
    "GLM_IDX_SCORE_GRAPH",
    "GLM_DSA_GATHER",
    "GLM_DSA_GATHER_MIN_CTX",
    "GLM_MLA_DECODE_EINSUM_FP16",
    "GLM_DSA_PREFILL_GATHER",
    "GLM_IDX_PREFILL_QUERY_TILE",
    "GLM_IDX_PREFILL_KEY_TILE",
    "GLM_MLA_LATENT_QSUB",
    "EXL3_GEMV_BSZ1",
    "GLM_PREFILL_PIPELINE",
    "GLM_PREFILL_PIPELINE_GRAPH",
    "GLM_F9_NONSM120_TF32",
)


def parse_reserve(raw: str) -> float | list[float]:
    if "," in raw:
        return [float(x) for x in raw.split(",")]
    return float(raw)


def round_page(n: int) -> int:
    return ((n + PAGE - 1) // PAGE) * PAGE


def build_input_ids(model: Model, tokenizer: Tokenizer, prompt: str) -> torch.Tensor:
    text = model.default_chat_prompt(prompt, None)
    return tokenizer.encode(text, encode_special_tokens=True).contiguous()


def reset_glm_runtime_state(model: Model) -> None:
    g_tensor_cache.drop_all()
    for name in list(vars(model)):
        if name.startswith("_prefill_graph_seg_") or name.startswith("_ls_graph_"):
            delattr(model, name)
    for module in model:
        begin_sequence = getattr(module, "_glm_begin_sequence", None)
        if begin_sequence is not None:
            begin_sequence()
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


def make_block_table(cache_tokens: int) -> torch.Tensor:
    pages = cache_tokens // PAGE
    return torch.arange(pages, dtype=torch.int32).view(1, pages)


def make_cache(model: Model, cache_tokens: int) -> Cache:
    return Cache(
        model,
        max_num_tokens=cache_tokens,
        layer_type=CacheLayer_fp16,
        max_history=1,
        max_batch_size=1,
    )


def draft_setup_at_least(mode: str, stage: str) -> bool:
    return DRAFT_SETUP_ORDER[mode] >= DRAFT_SETUP_ORDER[stage]


def sync_all_cuda_devices() -> None:
    if not torch.cuda.is_available():
        return
    for idx in range(torch.cuda.device_count()):
        torch.cuda.synchronize(torch.device(f"cuda:{idx}"))


def iter_object_graph(root):
    stack = [root]
    seen = set()
    while stack:
        obj = stack.pop()
        obj_id = id(obj)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        yield obj
        if isinstance(obj, (str, bytes, int, float, bool, type(None), torch.Tensor)):
            continue
        if isinstance(obj, dict):
            stack.extend(obj.values())
            continue
        if isinstance(obj, (list, tuple, set)):
            stack.extend(obj)
            continue
        if hasattr(obj, "__dict__"):
            stack.extend(vars(obj).values())


def collect_exl3_xh_ptrs(model: Model) -> list[tuple[int, str, str, int]]:
    rows = []
    seen_inners = set()
    for obj in iter_object_graph(model):
        inner = getattr(obj, "inner", None)
        inner_id = id(inner)
        if inner_id in seen_inners:
            continue
        bc = getattr(inner, "bc", None)
        get_ptr = getattr(bc, "xh_data_ptr", None)
        if get_ptr is None:
            continue
        seen_inners.add(inner_id)
        try:
            ptr = int(get_ptr())
        except TypeError:
            continue
        key = getattr(obj, "key", type(obj).__name__)
        device = str(getattr(getattr(inner, "trellis", None), "device", "?"))
        in_features = int(getattr(inner, "in_features", -1))
        rows.append((ptr, key, device, in_features))
    return rows


def log_exl3_xh_ptrs(label: str, model: Model) -> list[tuple[int, str, str, int]]:
    rows = collect_exl3_xh_ptrs(model)
    by_ptr = defaultdict(list)
    for ptr, key, device, in_features in rows:
        by_ptr[ptr].append((key, device, in_features))
    duplicate_ptrs = sum(1 for entries in by_ptr.values() if len(entries) > 1)
    print(
        f"[xh_ptrs] {label}: linears={len(rows)} "
        f"unique_ptrs={len(by_ptr)} duplicate_ptrs={duplicate_ptrs}",
        flush=True,
    )
    for ptr, entries in list(by_ptr.items())[:5]:
        key, device, in_features = entries[0]
        print(
            f"[xh_ptrs] {label}: sample ptr=0x{ptr:x} "
            f"device={device} in={in_features} key={key}",
            flush=True,
        )
    return rows


def log_xh_ptr_overlaps(
    target_rows: list[tuple[int, str, str, int]],
    draft_rows: list[tuple[int, str, str, int]],
) -> None:
    target_by_ptr = defaultdict(list)
    draft_by_ptr = defaultdict(list)
    for ptr, key, device, in_features in target_rows:
        target_by_ptr[ptr].append((key, device, in_features))
    for ptr, key, device, in_features in draft_rows:
        draft_by_ptr[ptr].append((key, device, in_features))
    overlaps = sorted(set(target_by_ptr) & set(draft_by_ptr))
    print(f"[xh_ptrs] target_draft_overlaps={len(overlaps)}", flush=True)
    for ptr in overlaps[:20]:
        t_keys = ", ".join(x[0] for x in target_by_ptr[ptr][:3])
        d_keys = ", ".join(x[0] for x in draft_by_ptr[ptr][:3])
        print(
            f"[xh_ptrs] overlap ptr=0x{ptr:x} "
            f"target=[{t_keys}] draft=[{d_keys}]",
            flush=True,
        )


@torch.inference_mode()
def zero_cache(cache: Cache) -> None:
    for layer in cache.layers.values():
        if layer.k is not None:
            layer.k.zero_()
        if layer.v is not None:
            layer.v.zero_()


@torch.inference_mode()
def prefill_prefix(
    model: Model,
    cache: Cache,
    block_table: torch.Tensor,
    input_ids: torch.Tensor,
    max_chunk: int,
) -> int:
    prefix_len = input_ids.shape[1] - 1
    for start in range(0, prefix_len, max_chunk):
        end = min(start + max_chunk, prefix_len)
        ids = input_ids[:, start:end].contiguous()
        params = {
            "attn_mode": "flash_attn",
            "block_table": block_table,
            "cache": cache,
            "cache_seqlens": torch.tensor([start], dtype=torch.int32),
        }
        apply_minimax_m3_env_params(params)
        model.prefill(ids, params)
    return prefix_len


@torch.inference_mode()
def forward_one(
    model: Model,
    cache: Cache,
    block_table: torch.Tensor,
    token_id: int,
    cache_pos: int,
    target_verify: bool,
    verifier_params: dict | None,
) -> tuple[int, list[int], dict, torch.Tensor | None]:
    params = {
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "cache": cache,
        "cache_seqlens": torch.tensor([cache_pos], dtype=torch.int32),
    }
    if target_verify:
        params["glm_target_verify"] = True
        params["glm_target_verify_num_tokens"] = 1
    if verifier_params:
        params.update(verifier_params)
    apply_minimax_m3_env_params(params)
    logits = model.forward(torch.tensor([[token_id]], dtype=torch.long), params)
    top = torch.topk(logits[0, 0, :].float(), k=5, dim=-1).indices.cpu().tolist()
    states = params.get("export_states") or []
    hidden = states[-1].clone() if states else None
    return int(top[0]), top, params, hidden


@torch.inference_mode()
def generate_current_oracle(
    model: Model,
    cache: Cache,
    block_table: torch.Tensor,
    input_ids: torch.Tensor,
    max_chunk: int,
    num_tokens: int,
    zero_target_cache: bool,
) -> list[int]:
    if zero_target_cache:
        zero_cache(cache)
    cache_pos = prefill_prefix(model, cache, block_table, input_ids, max_chunk)
    input_token = int(input_ids[0, -1].item())
    oracle = []
    for step in range(num_tokens):
        got, _, _, _ = forward_one(
            model,
            cache,
            block_table,
            input_token,
            cache_pos + step,
            False,
            None,
        )
        oracle.append(got)
        input_token = got
    return oracle


@torch.inference_mode()
def run_mtp_draft(
    model: Model,
    draft_model: Model,
    draft_cache: Cache,
    block_table: torch.Tensor,
    token_id: int,
    target_hidden: torch.Tensor,
    cache_pos: int,
    cpu_argmax: bool,
    clean_lm_head_params: bool,
    no_sample: bool,
    sample_stage: str,
) -> tuple[int | None, str]:
    params = {
        "target_hidden": target_hidden,
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "cache": draft_cache,
        "cache_seqlens": torch.tensor([cache_pos], dtype=torch.int32),
    }
    state = draft_model.forward(torch.tensor([[token_id]], dtype=torch.long), params)
    if no_sample:
        return None, "draft_forward"
    sample_params = {} if clean_lm_head_params else params
    lm_head = model.modules[model.logit_layer_idx]
    logits = lm_head.prepare_for_device(state, sample_params)
    if sample_stage == "prepare":
        return None, "lm_head_prepare"
    logits = lm_head.forward(logits, sample_params)
    if sample_stage == "forward":
        return None, "lm_head_forward"
    if cpu_argmax or sample_stage == "cpu_argmax":
        return int(torch.argmax(logits.detach().float().cpu(), dim=-1)[0, 0].item()), "cpu_argmax"
    return int(torch.argmax(logits, dim=-1)[0, 0].item()), "argmax"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--max_chunk", type=int, default=512)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", default="GLM/glm5_2_placement_5gpu_f7_tensorp.yaml")
    ap.add_argument("--tensor_p", action="store_true")
    ap.add_argument("--pattern", default=DEFAULT_PATTERN)
    ap.add_argument("--oracle_mode", choices=("fixed", "current"), default="fixed")
    ap.add_argument("--inject_mtp", action="store_true")
    ap.add_argument("--inject_mtp_no_sample", action="store_true")
    ap.add_argument(
        "--draft_setup",
        choices=tuple(DRAFT_SETUP_ORDER),
        default=None,
        help=(
            "How far to set up the MTP draft model before target replay. "
            "Defaults to verifier_params with --inject_mtp, otherwise none."
        ),
    )
    ap.add_argument("--drop_gtc_after_draft_setup", action="store_true")
    ap.add_argument("--sync_after_draft_setup", action="store_true")
    ap.add_argument("--draft_device", default="cuda:0")
    ap.add_argument("--log_exl3_xh_ptrs", action="store_true")
    ap.add_argument("--setup_only", action="store_true")
    ap.add_argument("--skip_runtime_reset", action="store_true")
    ap.add_argument("--zero_target_cache", action="store_true")
    ap.add_argument("--cpu_argmax", action="store_true")
    ap.add_argument(
        "--sample_stage",
        choices=("full", "prepare", "forward", "argmax", "cpu_argmax"),
        default="full",
        help=(
            "How far to run borrowed target lm_head sampling after the MTP block. "
            "full preserves the old replay behavior; prepare/forward stop before "
            "argmax and log draft=None."
        ),
    )
    ap.add_argument("--clean_lm_head_params", action="store_true")
    ap.add_argument("--zero_draft_cache", action="store_true")
    args = ap.parse_args()
    if args.cpu_argmax:
        args.sample_stage = "cpu_argmax"
    if args.draft_setup is None:
        args.draft_setup = "verifier_params" if args.inject_mtp else "none"
    if args.inject_mtp and not draft_setup_at_least(args.draft_setup, "verifier_params"):
        ap.error("--inject_mtp requires --draft_setup verifier_params")

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    draft_model = (
        Model.from_config(config, component="mtp")
        if draft_setup_at_least(args.draft_setup, "construct")
        else None
    )
    tokenizer = Tokenizer.from_config(config)
    input_ids = build_input_ids(model, tokenizer, args.prompt)
    oracle = BASELINE_CPUARGMAX_DEBUG40
    cache_tokens = max(
        round_page(input_ids.shape[1] + len(oracle) + 2),
        round_page(args.max_chunk),
    )

    print("=" * 74)
    print("GLM target-verify replay probe")
    print("=" * 74)
    print(f"model      : {args.model_dir}")
    print(f"prompt toks: {input_ids.shape[1]}")
    print(f"cache toks : {cache_tokens}")
    print(f"pattern    : {args.pattern}")
    print(f"draft setup: {args.draft_setup}")
    print(f"inject mtp : {args.inject_mtp}")
    print("env        : " + " ".join(
        f"{k}={os.environ[k]}" for k in ENV_KEYS_TO_LOG if k in os.environ
    ))

    cache = make_cache(model, cache_tokens)
    oracle_cache = make_cache(model, cache_tokens) if args.oracle_mode == "current" else None
    block_table = make_block_table(cache_tokens)
    draft_cache = None
    if args.inject_mtp:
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
        reserve_per_device=parse_reserve(args.reserve),
        segment_topology_yaml=args.placement_yaml,
        tensor_p=args.tensor_p,
    )
    print(f"[target load] {time.perf_counter() - t0:.1f}s; devices={model.active_devices}")
    target_xh_ptrs = log_exl3_xh_ptrs("target_after_load", model) if args.log_exl3_xh_ptrs else []
    if args.oracle_mode == "current":
        if not args.skip_runtime_reset:
            reset_glm_runtime_state(model)
        oracle = generate_current_oracle(
            model,
            oracle_cache,
            block_table,
            input_ids,
            args.max_chunk,
            min(len(args.pattern), len(BASELINE_CPUARGMAX_DEBUG40)),
            args.zero_target_cache,
        )
        print(f"[oracle] mode=current ids={oracle}", flush=True)
    verifier_params = None
    if draft_model is not None:
        print("[draft setup] constructed MTP model", flush=True)
    if draft_setup_at_least(args.draft_setup, "load"):
        t0 = time.perf_counter()
        draft_model.load(device=torch.device(args.draft_device), progressbar=True)
        print(f"[draft load] {time.perf_counter() - t0:.1f}s; devices={draft_model.active_devices}")
        if args.log_exl3_xh_ptrs:
            draft_xh_ptrs = log_exl3_xh_ptrs("draft_after_load", draft_model)
            log_xh_ptr_overlaps(target_xh_ptrs, draft_xh_ptrs)
    if draft_setup_at_least(args.draft_setup, "attach"):
        draft_model.attach_to(model)
        print("[draft setup] attached to target", flush=True)
    if draft_setup_at_least(args.draft_setup, "verifier_params"):
        verifier_params = draft_model.draft_verifier_params
        print("[draft setup] passing verifier params to target calls", flush=True)
    if draft_model is not None and args.sync_after_draft_setup:
        sync_all_cuda_devices()
        print("[draft setup] synchronized CUDA devices", flush=True)
    if draft_model is not None and args.drop_gtc_after_draft_setup:
        g_tensor_cache.drop_all()
        print("[draft setup] dropped g_tensor_cache", flush=True)
    if args.setup_only:
        return

    if not args.skip_runtime_reset:
        reset_glm_runtime_state(model)
    if draft_model is not None and not args.skip_runtime_reset:
        reset_glm_runtime_state(draft_model)
        if args.zero_draft_cache:
            zero_cache(draft_cache)
    if args.zero_target_cache:
        zero_cache(cache)
    cache_pos = prefill_prefix(model, cache, block_table, input_ids, args.max_chunk)
    input_token = int(input_ids[0, -1].item())
    last_hidden = None

    for step, mode in enumerate(args.pattern):
        if step >= len(oracle):
            break
        target_verify = mode.upper() == "V"
        if (
            args.inject_mtp and
            mode.upper() == "N" and
            step > 0 and
            last_hidden is not None
        ):
            draft_id, draft_stage = run_mtp_draft(
                model,
                draft_model,
                draft_cache,
                block_table,
                input_token,
                last_hidden,
                cache_pos + step,
                args.cpu_argmax,
                args.clean_lm_head_params,
                args.inject_mtp_no_sample,
                args.sample_stage,
            )
            print(
                f"[replay_mtp] before_step={step:02d} "
                f"in={input_token} stage={draft_stage} draft={draft_id}",
                flush=True,
            )
        got, top, params, hidden = forward_one(
            model,
            cache,
            block_table,
            input_token,
            cache_pos + step,
            target_verify,
            verifier_params,
        )
        expected = oracle[step]
        ok = got == expected
        print(
            f"[replay] step={step:02d} mode={mode.upper()} "
            f"in={input_token} expected={expected} got={got} ok={ok} "
            f"top={top} topk={params.get('_glm_dsa_topk') is not None}",
            flush=True,
        )
        if hidden is not None:
            last_hidden = hidden
        input_token = expected
        if not ok:
            raise SystemExit(2)


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
