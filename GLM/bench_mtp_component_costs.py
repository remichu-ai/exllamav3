#!/usr/bin/env python
"""
GLM-5.2 MTP component-cost benchmark.

Milestone 0 for the SGLang-style target-verify plan: measure the pieces that
must fit inside a profitable depth-2 speculative cycle before adding more
runtime machinery.

This script deliberately uses the real Generator/PageTable/cache paths and
patches only the loaded model instances in this process to time:

  * baseline sparse single-token target decode
  * MTP draft-head forward and lm_head/argmax
  * draft-only single-token target verify
  * optional current generic seqlen>1 target verify window
"""
from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict
from contextlib import contextmanager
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
class CaseResult:
    name: str
    prefill_toks: float
    ttft_ms: float
    decode_toks: float
    timed_tokens: int
    wall_s: float
    gen_ids: list[int]
    accepted: int
    rejected: int
    generator_profile: dict[str, list[float]] | None = None
    generator_verify_profile: dict[str, list[float]] | None = None


class SyncTimer:
    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = defaultdict(list)

    @contextmanager
    def region(self, name: str):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.samples[name].append((time.perf_counter() - t0) * 1000.0)

    def reset(self) -> None:
        self.samples.clear()

    def summary(self) -> dict[str, dict[str, float]]:
        out = {}
        for name, vals in self.samples.items():
            if not vals:
                continue
            total = sum(vals)
            out[name] = {
                "count": float(len(vals)),
                "total_ms": total,
                "mean_ms": total / len(vals),
                "min_ms": min(vals),
                "max_ms": max(vals),
            }
        return out


def parse_reserve(raw: str) -> float | list[float]:
    if "," in raw:
        return [float(x) for x in raw.split(",")]
    return float(raw)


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


def is_target_verify_params(params: dict | None) -> bool:
    if not params:
        return False
    return (
        params.get("glm_forward_mode") == "target_verify"
        or bool(params.get("glm_target_verify", False))
    )


def install_component_timers(
    model: Model,
    draft_model: Model,
    timer: SyncTimer,
) -> list:
    restore = []

    orig_model_forward = model.forward

    def timed_model_forward(input_ids: torch.Tensor, params: dict | None = None):
        params = params or {}
        seqlen = int(input_ids.shape[-1])
        if is_target_verify_params(params):
            name = "target_verify_generic_window" if seqlen > 1 else "target_verify_single_token"
        elif seqlen == 1:
            name = "target_decode_single_token"
        else:
            name = "target_prefill_or_extend"
        with timer.region(name):
            return orig_model_forward(input_ids=input_ids, params=params)

    model.forward = timed_model_forward
    restore.append(lambda: setattr(model, "forward", orig_model_forward))

    orig_draft_forward = draft_model.forward

    def timed_draft_forward(input_ids: torch.Tensor, params: dict | None = None):
        with timer.region("draft_head_forward"):
            return orig_draft_forward(input_ids=input_ids, params=params)

    draft_model.forward = timed_draft_forward
    restore.append(lambda: setattr(draft_model, "forward", orig_draft_forward))

    orig_sample = draft_model.sample_from_state

    def timed_sample_from_state(state: torch.Tensor, params: dict):
        with timer.region("draft_lm_head_argmax"):
            return orig_sample(state, params)

    draft_model.sample_from_state = timed_sample_from_state
    restore.append(lambda: setattr(draft_model, "sample_from_state", orig_sample))

    return restore


def run_case(
    name: str,
    model: Model,
    cache: Cache,
    tokenizer: Tokenizer,
    input_ids: torch.Tensor,
    max_chunk: int,
    n_warm: int,
    n_meas: int,
    draft_model: Model | None = None,
    draft_cache: Cache | None = None,
    num_draft_tokens: int | None = None,
) -> CaseResult:
    total_new = n_warm + n_meas
    generator = Generator(
        model=model,
        cache=cache,
        tokenizer=tokenizer,
        max_chunk_size=max_chunk,
        draft_model=draft_model,
        draft_cache=draft_cache,
        num_draft_tokens=num_draft_tokens,
    )
    job = Job(input_ids=input_ids, max_new_tokens=total_new, sampler=GreedySampler())
    generator.enqueue(job)

    timed = []
    gen_ids: list[int] = []
    n_decoded = 0
    eos_result = None
    t0 = time.perf_counter()
    while generator.num_remaining_jobs():
        it0 = time.perf_counter()
        results = generator.iterate()
        dt = time.perf_counter() - it0
        iter_ids = []
        for result in results:
            if result.get("stage") != "streaming":
                continue
            ids = result.get("token_ids")
            if ids is not None:
                iter_ids.extend(ids.reshape(-1).tolist())
            if result.get("eos"):
                eos_result = result
                break
        if iter_ids:
            prev_decoded = n_decoded
            gen_ids.extend(iter_ids)
            n_decoded += len(iter_ids)
            if prev_decoded >= n_warm:
                timed.extend([dt / len(iter_ids)] * len(iter_ids))

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    mean_dt = sum(timed) / len(timed) if timed else float("nan")
    decode_toks = 1.0 / mean_dt if mean_dt == mean_dt and mean_dt > 0 else float("nan")
    ttft = eos_result.get("time_prefill") if eos_result else None
    prefill_toks = input_ids.shape[1] / ttft if ttft and ttft > 0 else float("nan")
    accepted = int(eos_result.get("accepted_draft_tokens", 0)) if eos_result else 0
    rejected = int(eos_result.get("rejected_draft_tokens", 0)) if eos_result else 0
    generator_profile = {
        name: list(vals)
        for name, vals in getattr(generator, "mtp_draft_only_profile", {}).items()
    } or None
    generator_verify_profile = {
        name: list(vals)
        for name, vals in getattr(generator, "mtp_verify_profile", {}).items()
    } or None
    return CaseResult(
        name=name,
        prefill_toks=prefill_toks,
        ttft_ms=ttft * 1000.0 if ttft else float("nan"),
        decode_toks=decode_toks,
        timed_tokens=len(timed),
        wall_s=wall_s,
        gen_ids=gen_ids,
        accepted=accepted,
        rejected=rejected,
        generator_profile=generator_profile,
        generator_verify_profile=generator_verify_profile,
    )


def print_case(result: CaseResult, tokenizer: Tokenizer) -> None:
    total_draft = result.accepted + result.rejected
    acc_rate = result.accepted / total_draft if total_draft else 0.0
    text = tokenizer.decode(torch.tensor(result.gen_ids, dtype=torch.long)) if result.gen_ids else ""
    text = text.replace("\n", "\\n")[:160]
    print(
        f"[{result.name}] prefill={result.prefill_toks:.1f} tok/s "
        f"(TTFT={result.ttft_ms:.0f} ms) decode={result.decode_toks:.3f} tok/s "
        f"timed={result.timed_tokens} wall={result.wall_s:.1f}s"
    )
    if total_draft:
        print(
            f"[{result.name}] mtp accepted={result.accepted} rejected={result.rejected} "
            f"acc_rate={acc_rate:.3f}"
        )
    print(
        f"[{result.name}] gen tokens={len(result.gen_ids)} unique={len(set(result.gen_ids))} "
        f"max_run={max_repeat_run(result.gen_ids)} text={text!r}"
    )


def print_timer_report(title: str, timer: SyncTimer) -> None:
    summary = timer.summary()
    print(f"\n=== {title} component timings (synchronized wall ms) ===")
    print(f"{'region':<34}{'count':>8}{'mean_ms':>12}{'min_ms':>12}{'max_ms':>12}{'total_ms':>12}")
    for name in sorted(summary):
        row = summary[name]
        print(
            f"{name:<34}{int(row['count']):>8}{row['mean_ms']:>12.3f}"
            f"{row['min_ms']:>12.3f}{row['max_ms']:>12.3f}{row['total_ms']:>12.3f}"
        )


def print_generator_profile(result: CaseResult) -> None:
    if not result.generator_profile:
        return
    print(f"\n=== {result.name} generator draft-only profile (synchronized wall ms) ===")
    print(f"{'region':<34}{'count':>8}{'mean_ms':>12}{'min_ms':>12}{'max_ms':>12}{'total_ms':>12}")
    for name in sorted(result.generator_profile):
        vals = result.generator_profile[name]
        if not vals:
            continue
        total = sum(vals)
        print(
            f"{name:<34}{len(vals):>8}{total / len(vals):>12.3f}"
            f"{min(vals):>12.3f}{max(vals):>12.3f}{total:>12.3f}"
        )


def print_verify_profile(result: CaseResult) -> None:
    if not result.generator_verify_profile:
        return
    print(f"\n=== {result.name} generator generic-verify profile (synchronized wall ms) ===")
    print(f"{'region':<34}{'count':>8}{'mean_ms':>12}{'min_ms':>12}{'max_ms':>12}{'total_ms':>12}")
    for name in sorted(result.generator_verify_profile):
        vals = result.generator_verify_profile[name]
        if not vals:
            continue
        total = sum(vals)
        print(
            f"{name:<34}{len(vals):>8}{total / len(vals):>12.3f}"
            f"{min(vals):>12.3f}{max(vals):>12.3f}{total:>12.3f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=FULL_QUANT)
    ap.add_argument("--length", type=int, default=2048)
    ap.add_argument("--n_warm", type=int, default=3)
    ap.add_argument("--n_meas", type=int, default=12)
    ap.add_argument("--num_draft_tokens", type=int, default=2,
        help=(
            "Verifier depth for this run. Run once with 2 and once with 3 "
            "for the handover D2/D3 gate."
        ),
    )
    ap.add_argument("--max_chunk", type=int, default=2048)
    ap.add_argument("--reserve", type=str, default="16,16,5,2,2")
    ap.add_argument("--placement_yaml", type=str, default="GLM/glm5_2_placement_5gpu_f7_tensorp.yaml")
    ap.add_argument("--tensor_p", action="store_true")
    ap.add_argument("--run_generic", action="store_true",
                    help="Also run the current generic seqlen>1 verifier window.")
    ap.add_argument("--natural_text", action="store_true",
                    help="Use WikiText-2 test prose instead of repeated padding text.")
    args = ap.parse_args()

    reserve_per_device = parse_reserve(args.reserve)
    cache_size = round_page(args.length + args.n_warm + args.n_meas + args.num_draft_tokens + PAGE * 2)

    print("=" * 88)
    print(f"model_dir : {args.model_dir}")
    print(f"visible   : {torch.cuda.device_count()} GPU(s)")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"            cuda:{i} = {torch.cuda.get_device_name(i)} ({props.total_memory / 1e9:.1f} GB)")
    print(f"length={args.length} n_warm/n_meas={args.n_warm}/{args.n_meas} depth={args.num_draft_tokens} natural_text={args.natural_text}")
    print(f"cache_size={cache_size} max_chunk={args.max_chunk}")
    print(f"reserve={reserve_per_device} placement_yaml={args.placement_yaml} tensor_p={args.tensor_p}")
    print(
        "env: "
        f"GLM_DSA_SPARSE={os.environ.get('GLM_DSA_SPARSE', '0')} "
        f"GLM_MLA_B12X_LATENT={os.environ.get('GLM_MLA_B12X_LATENT', '0')} "
        f"GLM_MLA_B12X_EXTEND={os.environ.get('GLM_MLA_B12X_EXTEND', '0')} "
        f"GLM_DSA_GATHER={os.environ.get('GLM_DSA_GATHER', '0')} "
        f"GLM_TARGET_VERIFY_FUSED={os.environ.get('GLM_TARGET_VERIFY_FUSED', '0')}"
    )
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

    timer = SyncTimer()
    restore = install_component_timers(model, draft_model, timer)
    try:
        os.environ["GLM_MTP_GENERIC_VERIFY"] = "0"
        os.environ["GLM_MTP_DRAFT_ONLY_VERIFY"] = "1"
        timer.reset()
        baseline = run_case(
            "baseline_sparse",
            model,
            cache,
            tokenizer,
            input_ids,
            args.max_chunk,
            args.n_warm,
            args.n_meas,
        )
        print_case(baseline, tokenizer)
        print_timer_report("baseline_sparse", timer)

        os.environ["GLM_MTP_GENERIC_VERIFY"] = "0"
        os.environ["GLM_MTP_DRAFT_ONLY_VERIFY"] = "1"
        timer.reset()
        draft_only = run_case(
            "mtp_draft_only_verify_d2",
            model,
            cache,
            tokenizer,
            input_ids,
            args.max_chunk,
            args.n_warm,
            args.n_meas,
            draft_model=draft_model,
            draft_cache=draft_cache,
            num_draft_tokens=args.num_draft_tokens,
        )
        print_case(draft_only, tokenizer)
        print_timer_report("mtp_draft_only_verify_d2", timer)
        print_generator_profile(draft_only)

        generic = None
        if args.run_generic:
            os.environ["GLM_MTP_GENERIC_VERIFY"] = "1"
            os.environ["GLM_MTP_DRAFT_ONLY_VERIFY"] = "0"
            timer.reset()
            generic = run_case(
                "mtp_generic_verify_d2",
                model,
                cache,
                tokenizer,
                input_ids,
                args.max_chunk,
                args.n_warm,
                args.n_meas,
                draft_model=draft_model,
                draft_cache=draft_cache,
                num_draft_tokens=args.num_draft_tokens,
            )
            print_case(generic, tokenizer)
            print_timer_report("mtp_generic_verify_d2", timer)
            print_verify_profile(generic)

        print("\n=== speed-gate summary ===")
        base_ms = 1000.0 / baseline.decode_toks if baseline.decode_toks == baseline.decode_toks else float("nan")
        print(f"baseline single-token target decode: {base_ms:.2f} ms/token ({baseline.decode_toks:.3f} tok/s)")
        print("draft-only single-token target verify is the current lower-bound proxy.")
        print("Gate: target verifier <= 100 ms/window to continue, target <= 60 ms/window.")
        if generic is None:
            print("generic seqlen>1 verifier: not run (pass --run_generic to measure it).")
        else:
            row = timer.summary().get("target_verify_generic_window")
            if row:
                verifier_ms = row["mean_ms"]
                verdict = "PASS" if verifier_ms <= 100.0 else "FAIL"
                print(
                    f"generic seqlen>1 verifier gate: {verdict}; "
                    f"{verifier_ms:.2f} ms/window (hard gate <= 100, target <= 60)"
                )
    finally:
        for fn in reversed(restore):
            fn()
        try:
            for module in model.modules:
                module.unload()
            for module in draft_model.modules:
                module.unload()
        except Exception:
            pass


if __name__ == "__main__":
    main()
