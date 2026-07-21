#!/usr/bin/env python
"""
GLM-5.2 MTP target-verify whole-window microbench.

This is Gate-0 tooling for the SGLang-style MTP work. It times CUDA events
around the full generic `[current, draft...]` target-verify forward, for one or
more verifier depths, without changing production/default runtime behavior.

Typical use:

  GLM_MTP_TV_GRAPH=1 GLM_MTP_TV_BMM_ATTN=1 \
  python -u GLM/bench_mtp_verify_window.py --length 16384 --depths 2,3 --natural_text

Backends are explicit:
- scalar: existing paged scalar fused TV kernel (`GLM_TARGET_VERIFY_FUSED=1`)
- bmm: experimental tensor-core BMM TV attention (`GLM_MTP_TV_BMM_ATTN=1`)
- fallback: existing torch gather-prefill fallback
- extend: route target-verify windows through normal extend/dense-decode-mirror paths
"""
from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass

import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa: F401
from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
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

_NATURAL_TEXT_CACHE: str | None = None


def _load_natural_corpus() -> str:
    """Load WikiText-2 test prose from the local HuggingFace cache."""
    global _NATURAL_TEXT_CACHE
    if _NATURAL_TEXT_CACHE is not None:
        return _NATURAL_TEXT_CACHE
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    _NATURAL_TEXT_CACHE = "\n\n".join(t for t in ds["text"] if t.strip())
    return _NATURAL_TEXT_CACHE


@dataclass
class DepthResult:
    depth: int
    captured_windows: int
    measured_windows: int
    mean_ms: float
    min_ms: float
    max_ms: float
    ideal_tok_s: float
    accepted: int
    rejected: int
    gen_ids: list[int]
    wall_s: float


def parse_reserve(raw: str) -> float | list[float]:
    if "," in raw:
        return [float(x) for x in raw.split(",")]
    return float(raw)


def parse_depths(raw: str) -> list[int]:
    depths = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not depths:
        raise ValueError("--depths must contain at least one integer")
    if any(d < 1 for d in depths):
        raise ValueError("all depths must be >= 1")
    if len(set(depths)) != len(depths):
        raise ValueError("--depths must not repeat depths; use separate process invocations for repeats")
    return depths


def round_page(n: int) -> int:
    return ((n + PAGE - 1) // PAGE) * PAGE


def build_input_ids(
    tokenizer: Tokenizer,
    model: Model,
    target_len: int,
    natural_text: bool = False,
) -> torch.Tensor:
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


def set_sparse_config(mlas: list[MLA], sparse: bool) -> None:
    os.environ["GLM_DSA_SPARSE"] = "1" if sparse else "0"
    extend_on = os.environ.get("GLM_MLA_B12X_EXTEND", "0") == "1"
    for m in mlas:
        m._b12x_latent_wanted = bool(sparse) and sm120(m.device)
        m._b12x_extend_wanted = bool(sparse) and extend_on and sm120(m.device)


def max_repeat_run(ids: list[int]) -> int:
    best = cur = 0
    last = None
    for token_id in ids:
        cur = cur + 1 if token_id == last else 1
        best = max(best, cur)
        last = token_id
    return best


def is_target_verify(input_ids: torch.Tensor, params: dict | None) -> bool:
    if not params:
        return False
    return (
        input_ids.shape[-1] > 1 and
        (
            params.get("glm_forward_mode") == "target_verify" or
            bool(params.get("glm_target_verify", False))
        )
    )


def install_window_timer(
    model: Model,
    profile_window_start: int = -1,
    profile_window_count: int = 0,
    debug_windows: int = 0,
) -> dict:
    state = {"events": [], "shapes": [], "profiled_windows": []}
    orig_forward = model.forward

    def timed_forward(input_ids: torch.Tensor, params: dict | None = None):
        params = params or {}
        if not is_target_verify(input_ids, params):
            return orig_forward(input_ids=input_ids, params=params)

        window_idx = len(state["events"])
        profile_this = (
            torch.cuda.is_available() and
            profile_window_count > 0 and
            profile_window_start <= window_idx < profile_window_start + profile_window_count
        )
        if profile_this:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            torch.cuda.nvtx.range_push(f"tv_window_{window_idx}")

        if not torch.cuda.is_available():
            t0 = time.perf_counter()
            out = orig_forward(input_ids=input_ids, params=params)
            state["events"].append((t0, time.perf_counter(), False))
        else:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            try:
                out = orig_forward(input_ids=input_ids, params=params)
                if debug_windows > 0 and window_idx < debug_windows:
                    torch.cuda.synchronize()
                    logits = out.detach().float().cpu()
                    row_argmax = logits.argmax(dim=-1).reshape(-1).tolist()
                    row_top2 = logits.topk(2, dim=-1).indices.reshape(-1, 2).tolist()
                    cache_seqlens = params.get("cache_seqlens")
                    positions = params.get("positions")
                    verify_positions = params.get("glm_verify_positions")
                    idx_lens = []
                    for module in model:
                        if isinstance(module, MLA) and getattr(module, "_glm_idx_kcache", None) is not None:
                            idx_lens.append((int(module.layer_idx), int(module._glm_idx_kcache_len)))
                            if len(idx_lens) >= 8:
                                break
                    print(
                        "[window_debug] "
                        f"idx={window_idx} "
                        f"input={input_ids.detach().cpu().reshape(-1).tolist()} "
                        f"cache={cache_seqlens.detach().cpu().reshape(-1).tolist() if cache_seqlens is not None else None} "
                        f"positions={positions.detach().cpu().reshape(-1).tolist() if positions is not None else None} "
                        f"verify_positions={verify_positions.detach().cpu().reshape(-1).tolist() if verify_positions is not None else None} "
                        f"argmax={row_argmax} top2={row_top2} idx_lens={idx_lens}",
                        flush=True,
                    )
                end.record()
            finally:
                if profile_this:
                    torch.cuda.synchronize()
                    torch.cuda.nvtx.range_pop()
                    torch.cuda.cudart().cudaProfilerStop()
                    state["profiled_windows"].append(window_idx)
            state["events"].append((start, end, True))
        state["shapes"].append((
            int(input_ids.shape[0]),
            int(input_ids.shape[-1]),
            int(params.get("glm_verify_num_tokens", params.get("glm_target_verify_num_tokens", input_ids.shape[-1]))),
        ))
        return out

    model.forward = timed_forward
    state["restore"] = lambda: setattr(model, "forward", orig_forward)
    return state


def elapsed_ms(events: list[tuple]) -> list[float]:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    out = []
    for start, end, is_cuda in events:
        if is_cuda:
            out.append(start.elapsed_time(end))
        else:
            out.append((end - start) * 1000.0)
    return out


def configure_backend(backend: str) -> None:
    os.environ["GLM_MTP_GENERIC_VERIFY"] = "1"
    os.environ["GLM_MTP_DRAFT_ONLY_VERIFY"] = "0"
    os.environ["GLM_TARGET_VERIFY_FUSED"] = "0"
    os.environ["GLM_MTP_TV_BMM_ATTN"] = "0"
    os.environ["GLM_MTP_TV_EXTEND"] = "0"
    if backend == "scalar":
        os.environ["GLM_TARGET_VERIFY_FUSED"] = "1"
    elif backend == "bmm":
        os.environ["GLM_MTP_TV_BMM_ATTN"] = "1"
    elif backend == "fallback":
        pass
    elif backend == "extend":
        os.environ["GLM_MTP_TV_EXTEND"] = "1"
    else:
        raise ValueError(f"unsupported backend: {backend}")

def run_depth(
    depth: int,
    backend: str,
    model: Model,
    draft_model: Model,
    cache: Cache,
    draft_cache: Cache,
    tokenizer: Tokenizer,
    input_ids: torch.Tensor,
    max_chunk: int,
    n_warm: int,
    n_meas: int,
    profile_window_start: int,
    profile_window_count: int,
    debug_windows: int,
) -> DepthResult:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    state = install_window_timer(model, profile_window_start, profile_window_count, debug_windows)
    total_windows = n_warm + n_meas
    # The generator stops before starting a verifier window that could overrun
    # max_new_tokens, so budget one extra window to ensure n_meas windows exist
    # after the warmup slice even when all draft tokens are accepted.
    max_new_tokens = max(1, (total_windows + 1) * (depth + 1))
    gen_ids: list[int] = []
    eos_result = None
    generator = Generator(
        model=model,
        cache=cache,
        tokenizer=tokenizer,
        max_chunk_size=max_chunk,
        draft_model=draft_model,
        draft_cache=draft_cache,
        num_draft_tokens=depth,
    )
    # Force the experimental generic seqlen>1 verifier for this measurement
    # harness only. Generator reads the env at construction, but make the mode
    # explicit here so the microbench cannot silently fall back to draft-only
    # verify and report `windows=0`.
    generator.mtp_draft = True
    generator.mtp_generic_verify = True
    generator.mtp_draft_only_verify = False
    generator.mtp_force_reject = False
    if generator.draft_model is not None:
        generator.draft_model.caps["mtp_force_reject"] = False
    generator.enqueue(Job(input_ids=input_ids, max_new_tokens=max_new_tokens, sampler=GreedySampler()))
    t0 = time.perf_counter()
    try:
        while generator.num_remaining_jobs():
            results = generator.iterate()
            for result in results:
                if result.get("stage") == "streaming":
                    ids = result.get("token_ids")
                    if ids is not None:
                        gen_ids.extend(ids.reshape(-1).tolist())
                    if result.get("eos"):
                        eos_result = result
                        break
    finally:
        state["restore"]()
    wall_s = time.perf_counter() - t0
    ms_all = elapsed_ms(state["events"])
    if not ms_all:
        raise RuntimeError(
            "No seqlen>1 target-verify windows were captured; "
            "the microbench did not exercise the generic verifier path"
        )
    measured = ms_all[n_warm:n_warm + n_meas]
    if measured:
        mean_ms = sum(measured) / len(measured)
        min_ms = min(measured)
        max_ms = max(measured)
        ideal_tok_s = (depth + 1) * 1000.0 / mean_ms
    else:
        mean_ms = min_ms = max_ms = ideal_tok_s = float("nan")
    accepted = int(eos_result.get("accepted_draft_tokens", 0)) if eos_result else 0
    rejected = int(eos_result.get("rejected_draft_tokens", 0)) if eos_result else 0
    return DepthResult(
        depth=depth,
        captured_windows=len(ms_all),
        measured_windows=len(measured),
        mean_ms=mean_ms,
        min_ms=min_ms,
        max_ms=max_ms,
        ideal_tok_s=ideal_tok_s,
        accepted=accepted,
        rejected=rejected,
        gen_ids=gen_ids,
        wall_s=wall_s,
    )


def print_result(result: DepthResult, tokenizer: Tokenizer) -> None:
    verdict = "PASS" if result.mean_ms == result.mean_ms and result.mean_ms <= 100.0 else "FAIL"
    total_draft = result.accepted + result.rejected
    acc_rate = result.accepted / total_draft if total_draft else 0.0
    text = tokenizer.decode(torch.tensor(result.gen_ids, dtype=torch.long)) if result.gen_ids else ""
    text = text.replace("\n", "\\n")[:160]
    print(
        f"[D{result.depth}] gate={verdict} windows={result.captured_windows} "
        f"measured={result.measured_windows} mean={result.mean_ms:.3f} ms "
        f"min={result.min_ms:.3f} max={result.max_ms:.3f} "
        f"ideal_emit={result.ideal_tok_s:.2f} tok/s"
    )
    print(
        f"[D{result.depth}] accepted={result.accepted} rejected={result.rejected} "
        f"acc_rate={acc_rate:.3f} wall={result.wall_s:.1f}s"
    )
    print(
        f"[D{result.depth}] gen tokens={len(result.gen_ids)} unique={len(set(result.gen_ids))} "
        f"max_run={max_repeat_run(result.gen_ids)} text={text!r}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("--length", type=int, default=2048)
    ap.add_argument("--depths", default="2,3",
                    help="Comma-separated verifier depths to measure, e.g. 2,3.")
    ap.add_argument("--backend", choices=("scalar", "bmm", "fallback", "extend"), default="scalar")
    ap.add_argument("--n_warm", type=int, default=3)
    ap.add_argument("--n_meas", type=int, default=6)
    ap.add_argument("--max_chunk", type=int, default=2048)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", type=str, default="GLM/glm5_2_placement_5gpu_f7_tensorp.yaml")
    ap.add_argument("--tensor_p", action="store_true")
    ap.add_argument("--natural_text", action="store_true",
                    help="Use WikiText-2 test prose instead of repeated padding text.")
    ap.add_argument("--profile_window_start", type=int, default=-1,
                    help="0-based target-verify window index at which to call cudaProfilerStart().")
    ap.add_argument("--profile_window_count", type=int, default=0,
                    help="Number of target-verify windows to bracket with cudaProfilerStart/Stop.")
    ap.add_argument("--debug_windows", type=int, default=0,
                    help="Print verifier input/logit/state summaries for the first N windows. Diagnostic only.")
    args = ap.parse_args()

    # This must run before model/generator construction; without it the
    # backend choice is cosmetic and every run measures whatever TV flags the
    # caller happened to export (the 2026-07-08 Phase 0 runs hit exactly that).
    configure_backend(args.backend)

    depths = parse_depths(args.depths)
    reserve_per_device = parse_reserve(args.reserve)
    cache_size = round_page(args.length + (args.n_warm + args.n_meas) * (max(depths) + 1) + PAGE * 2)

    print("=" * 88)
    print(f"model_dir : {args.model_dir}")
    print(f"backend   : {args.backend}")
    print("tv flags  : " + " ".join(
        f"{k}={os.environ.get(k)}" for k in (
            "GLM_MTP_GENERIC_VERIFY", "GLM_MTP_DRAFT_ONLY_VERIFY",
            "GLM_TARGET_VERIFY_FUSED", "GLM_MTP_TV_BMM_ATTN",
            "GLM_MTP_TV_EXTEND", "GLM_MTP_TV_GRAPH", "GLM_DSA_GATHER_MIN_CTX",
        )))
    print(f"depths    : {depths}")
    print(f"visible   : {torch.cuda.device_count()} GPU(s)")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"            cuda:{i} = {torch.cuda.get_device_name(i)} ({props.total_memory / 1e9:.1f} GB)")
    print(f"length={args.length} n_warm/n_meas={args.n_warm}/{args.n_meas} natural_text={args.natural_text}")
    print(f"cache_size={cache_size} max_chunk={args.max_chunk}")
    print(f"reserve={reserve_per_device} placement_yaml={args.placement_yaml} tensor_p={args.tensor_p}")
    if args.profile_window_count > 0:
        print(
            f"nsys range: profile_window_start={args.profile_window_start} "
            f"profile_window_count={args.profile_window_count}"
        )
    if args.debug_windows > 0:
        print(f"debug_windows={args.debug_windows} (timings include diagnostic sync/copy overhead)")
    print("Gate: whole verifier window <= 100 ms/window hard gate, <= 60 ms target")
    print("=" * 88)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=cache_size, layer_type=CacheLayer_fp16)
    t0 = time.time()
    if args.placement_yaml:
        model.load(
            progressbar=True,
            autosplit_no_forward=True,
            reserve_per_device=reserve_per_device,
            segment_topology_yaml=args.placement_yaml,
            tensor_p=args.tensor_p,
        )
    else:
        model.load(progressbar=True, autosplit_no_forward=True, reserve_per_device=reserve_per_device)
    print(f"\n[load] target in {time.time() - t0:.1f}s; devices={model.active_devices}")

    if "mtp" not in config.model_classes:
        raise RuntimeError("Model config does not expose an MTP component")
    draft_model = Model.from_config(config, component="mtp")
    draft_cache = Cache(draft_model, max_num_tokens=cache_size, layer_type=CacheLayer_fp16)
    t0 = time.time()
    draft_model.load(device=torch.device("cuda:0"), progressbar=True)
    print(f"[load] draft MTP head in {time.time() - t0:.1f}s on cuda:0")

    tokenizer = Tokenizer.from_config(config)
    mlas = [m for m in model if isinstance(m, MLA)]
    set_sparse_config(mlas, True)
    print(f"[mla] layers={len(mlas)} b12x_capable={sum(m._b12x_latent_wanted for m in mlas)}")

    input_ids = build_input_ids(tokenizer, model, args.length, natural_text=args.natural_text)
    print(f"[prompt] {input_ids.shape[1]} tokens ({'WikiText-2 natural prose' if args.natural_text else 'padded repeat'})")

    try:
        for depth in depths:
            print(f"\n=== backend={args.backend} depth={depth} ===")
            result = run_depth(
                depth,
                args.backend,
                model,
                draft_model,
                cache,
                draft_cache,
                tokenizer,
                input_ids,
                args.max_chunk,
                args.n_warm,
                args.n_meas,
                args.profile_window_start,
                args.profile_window_count,
                args.debug_windows,
            )
            print_result(result, tokenizer)
            if os.environ.get("GLM_MTP_TV_GRAPH_DEBUG", "0") != "0":
                print(f"[tv_graph_debug] {getattr(model, '_tv_graph_debug_counts', {})}")
    finally:
        try:
            for module in model.modules:
                module.unload()
            for module in draft_model.modules:
                module.unload()
        except Exception:
            pass


if __name__ == "__main__":
    main()
