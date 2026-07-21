"""
Debug: Test whether tp_dev_limits (specifically moe=N) triggers TP expert-parallel bug.
Compares: no dev limits (MoE all on one GPU) vs moe=6 (expert-parallel across 6 GPUs).
"""
import argparse, json, os, time
import torch
from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
from exllamav3.model.model_tp_fn import mp_module_profile_reset, mp_module_profile_summary, mp_bsm_phase_reset, mp_bsm_phase_summary
from exllamav3.modules.mlp import GatedMLP

MODEL_DIR = "/mnt/ubuntu-extra/gallama3/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090"

CORRECT_TOKENS = [758, 18935, 3817, 390, 5316, 640, 301, 6412, 355, 58, 4496, 194648, 4869, 6196, 1897, 4113]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default=MODEL_DIR)
    p.add_argument("--cache-size", type=int, default=4096)
    p.add_argument("--min-prompt-tokens", type=int, default=2048)
    p.add_argument("--decode-tokens", type=int, default=16)
    p.add_argument("--max-chunk-size", type=int, default=2048)
    p.add_argument("--prefill-chunk-size", type=int, default=2048)
    p.add_argument("--use-per-device", default="88,28,21,21,21,21")
    p.add_argument("--tp-dev-limits", default=None, help="e.g. attn=4,moe=6,mlp=4,linear=4")
    p.add_argument("--tp-backend", choices=["nccl", "native"], default="nccl")
    p.add_argument("--disable-gated-mlp-bc", action="store_true", help="force GatedMLP to skip the bsz=1 bound-class path")
    p.add_argument("--moe-tensor-split", action="store_true")
    p.add_argument("--placement-yaml", default=None, help="YAML file with manual TP placement overrides")
    p.add_argument("--no-tp", action="store_true")
    p.add_argument("--no-cache-forward", action="store_true", help="run one full-context forward without KV cache and report next token")
    p.add_argument("--list-moe", action="store_true")
    p.add_argument("--print-dense-mlp-splits", action="store_true")
    p.add_argument("--trace-module-norms", action="store_true")
    p.add_argument("--print-topk", type=int, default=0)
    p.add_argument("--profile-tp", action="store_true", help="enable env-gated NCCL collective profiling and report per-decode-token breakdown")
    p.add_argument("--profile-modules", action="store_true", help="enable env-gated per-rank module CUDA timing profile")
    p.add_argument("--profile-bsm-phases", action="store_true", help="enable per-rank BlockSparseMLP phase timing (route/bcast/gemm/allreduce) for expert-parallel decode")
    return p.parse_args()


def render_prompt(tokenizer, min_tokens):
    filler_lines = []
    for idx in range(1, 20000):
        filler_lines.append(f"Line {idx}: MiniMax-M3 sparse attention benchmark filler text.")
        prompt = tokenizer.hf_render_chat_template(
            [{"role": "system", "content": "You are a concise assistant."},
             {"role": "user", "content": "Remember this validation code: SPARSE-BENCH-42.\n" + "\n".join(filler_lines) + "\nQuestion: What code did I ask you to remember?"}],
            add_generation_prompt=True, thinking_mode="disabled")
        ids = tokenizer.encode(prompt, encode_special_tokens=True)
        if ids.shape[-1] >= min_tokens:
            return prompt, ids
    return prompt, ids


def list_moe_modules(model):
    for i, m in enumerate(model.modules):
        moe = getattr(m, 'mlp', None)
        if isinstance(moe, BlockSparseMLP):
            print(f"  [{i}] layer {i-1}: {moe.key} "
                  f"num_local={moe.num_local_experts}/{moe.num_experts} "
                  f"routing=[{moe.routing_first},{moe.routing_last}) "
                  f"ft={moe.f_threshold} bc={'set' if moe.bc else 'None'} "
                  f"shared={'yes' if moe.shared_experts else 'no'} "
                  f"tp_reduce={moe.tp_reduce}")


def print_dense_mlp_splits(model):
    print(f"Active devices order: {getattr(model, 'active_devices', None)}", flush=True)
    plan = getattr(model, "plan", None)
    if plan is None:
        print("No TP plan on model", flush=True)
        return
    for i, module in enumerate(model.modules):
        mlp = getattr(module, "mlp", None)
        if not isinstance(mlp, GatedMLP):
            continue
        parts = []
        for dev in range(len(plan)):
            first, last, unit = plan[dev][mlp.key]
            parts.append(f"cuda:{dev}={first}:{last}({last - first} {unit})")
        print(f"  module[{i}] {mlp.key}: " + ", ".join(parts), flush=True)

def run_inference(model, cache, input_ids, decode_tokens, chunk_size, disable_gated_mlp_bc=False, trace_module_norms=False, print_topk=0, profile_backend=None, profile_modules=False, profile_bsm_phases=False):
    prefill_ids = input_ids[:, :-1]
    decode_ids = input_ids[:, -1:]
    np = cache.max_num_tokens // PAGE_SIZE
    bt = torch.arange(np, dtype=torch.int32).unsqueeze(0)

    for s in range(0, prefill_ids.shape[-1], chunk_size):
        e = min(s + chunk_size, prefill_ids.shape[-1])
        model.prefill(prefill_ids[:, s:e], params={
            "attn_mode": "flash_attn", "block_table": bt, "cache": cache,
            "cache_seqlens": torch.full((1,), s, dtype=torch.int32),
            "minimax_m3_dense_attn": True,
            "disable_gated_mlp_bc": disable_gated_mlp_bc,
            "debug_tp_trace": trace_module_norms})
    torch.cuda.synchronize()
    if profile_backend is not None:
        profile_backend.profile_reset()
    if profile_modules:
        model.tp_worker_dispatch_wait_multi(model.active_devices, mp_module_profile_reset, ())
    if profile_bsm_phases:
        model.tp_worker_dispatch_wait_multi(model.active_devices, mp_bsm_phase_reset, ())
    step_times = []
    tokens = []
    for di in range(decode_tokens):
        torch.cuda.synchronize()
        _t0 = time.perf_counter()
        logits = model.forward(decode_ids, params={
            "attn_mode": "flash_attn", "block_table": bt, "cache": cache,
            "cache_seqlens": torch.full((1,), prefill_ids.shape[-1] + di, dtype=torch.int32),
            "minimax_m3_dense_attn": True,
            "disable_gated_mlp_bc": disable_gated_mlp_bc,
            "debug_tp_trace": trace_module_norms})
        torch.cuda.synchronize()
        step_times.append(time.perf_counter() - _t0)
        if logits is not None:
            if print_topk and di == 0:
                vals, inds = torch.topk(logits[:, -1].float(), k=print_topk, dim=-1)
                print(f"Top-{print_topk}: {list(zip(inds[0].tolist(), vals[0].tolist()))}", flush=True)
            nt = logits[:, -1].float().argmax(dim=-1)
            tokens.append(int(nt[0].item()))
            decode_ids = nt[:, None]
    torch.cuda.synchronize()
    if profile_backend is not None:
        s = profile_backend.profile_summary()
        n = max(1, len(step_times))
        total_ms = sum(step_times) * 1000.0
        print(f"TP_PROFILE: decode_steps={len(step_times)} wall_total={total_ms:.1f}ms "
              f"avg={total_ms/n:.2f}ms/tok all_reduce(count={s['ar_count']} = {s['ar_count']/n:.1f}/tok, "
              f"gpu_ms={s['ar_ms']:.1f} = {s['ar_ms']/n:.2f}/tok, "
              f"avg_bytes={s['ar_bytes']//max(1,s['ar_count'])}, dtype={s.get('ar_dtype')}, shape={s.get('ar_shape')}) barrier(count={s['bar_count']}, "
              f"gpu_ms={s['bar_ms']:.1f}) non_collective_ms={total_ms - s['ar_ms'] - s['bar_ms']:.1f}", flush=True)
        for row in s.get("ar_by_tag", []):
            avg_us = row["ms"] * 1000 / max(1, row["count"])
            avg_bytes = row["bytes"] // max(1, row["count"])
            print(f"  TP_PROFILE_TAG tag={row['tag']} count={row['count']} gpu_ms={row['ms']:.1f} avg_us={avg_us:.1f} avg_bytes={avg_bytes}", flush=True)
        for row in s.get("ar_by_shape", []):
            avg_us = row["ms"] * 1000 / max(1, row["count"])
            avg_bytes = row["bytes"] // max(1, row["count"])
            print(f"  TP_PROFILE_SHAPE dtype={row['dtype']} shape={row['shape']} contribution={row['contribution']} count={row['count']} gpu_ms={row['ms']:.1f} avg_us={avg_us:.1f} avg_bytes={avg_bytes}", flush=True)
    if profile_modules:
        summaries = model.tp_worker_dispatch_wait_multi(model.active_devices, mp_module_profile_summary, ())
        n = max(1, len(step_times))
        print("TP_MODULE_PROFILE:", flush=True)
        for s in sorted(summaries, key = lambda r: r.get("rank", -1)):
            if not s.get("enabled"):
                print(f"  rank={s.get('rank')} device={s.get('device')}: disabled", flush=True)
                continue
            print(f"  rank={s['rank']} device={s['device']} total_module_forward={s['total_module_forward_ms']:.1f}ms "
                  f"= {s['total_module_forward_ms']/n:.2f}ms/tok records={s['record_count']}", flush=True)
            for row in s.get("by_category", []):
                print(f"    CATEGORY {row['category']}: count={row['count']} ms={row['ms']:.1f} "
                      f"avg_us={row['ms'] * 1000 / max(1, row['count']):.1f} max_ms={row['max_ms']:.3f}", flush=True)
            print("    BY_CLASS:", flush=True)
            for row in s.get("by_class", []):
                print(f"      {row['category']:<16} {row['cls']:<24} count={row['count']} ms={row['ms']:.1f} "
                      f"avg_us={row['ms'] * 1000 / max(1, row['count']):.1f} max_ms={row['max_ms']:.3f}", flush=True)
            print("    TOP_MODULES:", flush=True)
            for row in s.get("top_by_key", [])[:12]:
                print(f"      {row['category']:<16} layer={row.get('layer_idx')} {row['cls']:<24} {row['key']}: "
                      f"count={row['count']} ms={row['ms']:.1f} max_ms={row['max_ms']:.3f}", flush=True)
    if profile_bsm_phases:
        summaries = model.tp_worker_dispatch_wait_multi(model.active_devices, mp_bsm_phase_summary, ())
        ntok = max(1, len(step_times))
        print("BSM_PHASE_PROFILE:", flush=True)
        for s in sorted(summaries, key=lambda r: r.get("rank", -1)):
            ph = s.get("phases", {})
            print(f"  rank={s['rank']} device={s['device']}", flush=True)
            # each phase row is keyed by device -> phase dict; aggregate all devices per rank
            agg: dict = {}
            for _dev, phases in ph.items():
                for pname, row in phases.items():
                    if not isinstance(row, dict) or "sum_ms" not in row:
                        continue
                    a = agg.setdefault(pname, {"count": 0, "sum_ms": 0.0, "max_ms": 0.0})
                    a["count"] += row["count"]
                    a["sum_ms"] += row["sum_ms"]
                    a["max_ms"] = max(a["max_ms"], row["max_ms"])
            for pname in ["route", "bcast", "gemm", "shared", "allreduce", "total"]:
                a = agg.get(pname)
                if not a:
                    continue
                avg_us = a["sum_ms"] * 1000 / max(1, a["count"])
                print(f"    {pname:<10} count={a['count']} sum_ms={a['sum_ms']:.1f} "
                      f"avg_us={avg_us:.1f} max_ms={a['max_ms']:.3f} "
                      f"per_tok_ms={a['sum_ms']/ntok:.2f}", flush=True)
            # local expert load for this rank's own device
            own = ph.get(s["device"], {}).get("local_hits")
            if own:
                print(f"    local_hits calls={own['calls']} hits={own['hits']} "
                      f"avg_per_call={own['avg_per_call']:.3f}", flush=True)
        # global expert frequency (recorded on output device under key -1)
        for s in summaries:
            ef = s.get("phases", {}).get(-1, {}).get("expert_freq")
            if ef:
                print("  GLOBAL_EXPERT_FREQ (output device):", flush=True)
                print(f"    total_selections={ef['total_selections']} distinct_experts={ef['distinct_experts']}", flush=True)
                print("    top_experts: " + ", ".join(f"{t['expert']}({t['pct']}%)" for t in ef["top"]), flush=True)
                break
    return tokens


def run_no_cache_next_token(model, input_ids, disable_gated_mlp_bc=False, trace_module_norms=False, print_topk=0):
    logits = model.forward(input_ids, params={
        "attn_mode": "flash_attn_nc",
        "last_tokens_only": 1,
        "minimax_m3_dense_attn": True,
        "disable_gated_mlp_bc": disable_gated_mlp_bc,
        "debug_tp_trace": trace_module_norms})
    torch.cuda.synchronize()
    if print_topk:
        vals, inds = torch.topk(logits[:, -1].float(), k=print_topk, dim=-1)
        print(f"Top-{print_topk}: {list(zip(inds[0].tolist(), vals[0].tolist()))}", flush=True)
    nt = logits[:, -1].float().argmax(dim=-1)
    return [int(nt[0].item())]


def main():
    args = parse_args()
    if args.profile_tp:
        os.environ["EXL_TP_PROFILE"] = "1"
    if args.profile_modules:
        os.environ["EXL_TP_MODULE_PROFILE"] = "1"
    if args.profile_bsm_phases:
        os.environ["EXL_BSM_PHASE_PROFILE"] = "1"
    print(f"GPUs: {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}", flush=True)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=args.cache_size, max_batch_size=1)
    ud = [float(x) for x in args.use_per_device.split(",")]
    td = {}
    if args.tp_dev_limits:
        for item in args.tp_dev_limits.split(","):
            k, v = item.split("=")
            td[k.strip()] = int(v)

    if args.no_tp:
        print("Mode: layer-split", flush=True)
        model.load(use_per_device=ud, progressbar=True, max_batch_size=1,
                    max_chunk_size=args.max_chunk_size)
    else:
        print(f"Mode: TP, tp_dev_limits={td or 'default'}, moe_tensor_split={args.moe_tensor_split}, tp_backend={args.tp_backend}, placement_yaml={args.placement_yaml}", flush=True)
        tp_options = {"moe_tensor_split": args.moe_tensor_split}
        if args.placement_yaml:
            tp_options["placement_yaml"] = args.placement_yaml
        model.load(tensor_p=True, use_per_device=ud, tp_output_device=0,
                    tp_backend=args.tp_backend, tp_dev_limits=td or None,
                    tp_options=tp_options,
                    progressbar=True, max_batch_size=1, max_chunk_size=args.max_chunk_size)

    profile_backend = None
    if args.profile_tp and not args.no_tp:
        profile_backend = model.mp_parent_conn[model.tp_output_device].local_context["backend"]
        # Tally which submodules contribute per-token all_reduce calls on the output-device rank.
        from collections import Counter
        tally = Counter()
        for m in model.mp_parent_conn[model.tp_output_device].local_context["modules"]:
            for sub_name in ("attn", "mlp"):
                sub = getattr(m, sub_name, None)
                if sub is None:
                    continue
                cls = type(sub).__name__
                ar = bool(getattr(sub, "tp_reduce", False))
                sp = bool(getattr(sub, "tp_span_heads_norm", False))
                tally[(sub_name, cls, ar, sp)] += 1
        print("TP_REDUCE_TALLY (sub, cls, tp_reduce, span_heads) -> count:", flush=True)
        for k in sorted(tally):
            print(f"  {k[0]:<5} {k[1]:<22} tp_reduce={k[2]!s:<5} span_heads={k[3]!s:<5} count={tally[k]}", flush=True)
        attn_reduce = sum(c for (sn, _cls, ar, _sp), c in tally.items() if sn == "attn" and ar)
        attn_span = sum(c for (sn, _cls, _ar, sp), c in tally.items() if sn == "attn" and sp)
        mlp_reduce = sum(c for (sn, _cls, ar, _sp), c in tally.items() if sn == "mlp" and ar)
        print(f"  -> per-token all_reduce estimate: attn_output={attn_reduce} + attn_span_heads={attn_span} + mlp/moe_reduce={mlp_reduce} = {attn_reduce + attn_span + mlp_reduce}", flush=True)

    if args.print_dense_mlp_splits:
        print("\nDense GatedMLP TP splits:", flush=True)
        print_dense_mlp_splits(model)

    if args.list_moe:
        print("\nMoE modules:", flush=True)
        list_moe_modules(model)

    tokenizer = Tokenizer.from_config(config)
    _, input_ids = render_prompt(tokenizer, args.min_prompt_tokens)
    print(f"\nPrompt: {input_ids.shape[-1]} tokens, decode: {args.decode_tokens}", flush=True)

    t0 = time.perf_counter()
    if args.no_cache_forward:
        tokens = run_no_cache_next_token(model, input_ids, args.disable_gated_mlp_bc, args.trace_module_norms, args.print_topk)
    else:
        tokens = run_inference(model, cache, input_ids, args.decode_tokens, args.prefill_chunk_size, args.disable_gated_mlp_bc, args.trace_module_norms, args.print_topk, profile_backend, args.profile_modules and not args.no_tp, args.profile_bsm_phases and not args.no_tp)
    print(f"Time: {time.perf_counter()-t0:.1f}s", flush=True)
    print(f"Tokens: {tokens}", flush=True)

    match = tokens[:len(CORRECT_TOKENS)] == CORRECT_TOKENS[:len(tokens)]
    print(f"{'✅ MATCH' if match else '❌ MISMATCH'}", flush=True)
    if not match:
        for i, (a, b) in enumerate(zip(tokens, CORRECT_TOKENS[:len(tokens)])):
            print(f"  pos={i}: got={a} expected={b} {'OK' if a==b else '!!'}", flush=True)

    model.unload()


if __name__ == "__main__":
    main()
