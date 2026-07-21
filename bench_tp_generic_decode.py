"""Generic TP-vs-layer-split decode benchmark for any EXL3 model.

Measures steady-state decode tok/s with proper warmup. Not MiniMax-specific.
"""
import argparse
import time
import torch

from exllamav3 import Cache, Config, Model, Tokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--prompt-tokens", type=int, default=2048)
    p.add_argument("--decode-tokens", type=int, default=64)
    p.add_argument("--cache-size", type=int, default=4096)
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--max-chunk-size", type=int, default=2048)
    p.add_argument("--tp", action="store_true", help="tensor parallel (else layer split)")
    p.add_argument("--tp-backend", default="native")
    p.add_argument("--use-per-device", default=None, help="comma-separated GB; overrides reserve")
    p.add_argument("--reserve-per-device", default=None, help="comma-separated GB")
    p.add_argument("--profile-tp", action="store_true", help="read NCCL collective profile after decode")
    return p.parse_args()


def render_prompt(tokenizer, min_tokens):
    lines = []
    for idx in range(1, 20000):
        lines.append(f"Line {idx}: Generic decode benchmark filler text.")
        prompt = (
            "Remember this validation code: BENCH-42.\n"
            + "\n".join(lines)
            + "\nQuestion: What code did I ask you to remember?"
        )
        ids = tokenizer.encode(prompt, encode_special_tokens=True)
        if ids.shape[-1] >= min_tokens:
            return ids
    return ids


def main():
    args = parse_args()
    print("cuda devices", torch.cuda.device_count(),
          [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=args.cache_size, max_batch_size=1)

    upd = None
    rpd = None
    if args.use_per_device:
        upd = [float(x) for x in args.use_per_device.split(",")]
    elif args.reserve_per_device:
        rpd = [float(x) for x in args.reserve_per_device.split(",")]

    mode = "tensor_p" if args.tp else "layer_split"
    print(f"loading mode={mode} backend={args.tp_backend} use_per_device={upd} reserve_per_device={rpd}", flush=True)
    t0 = time.perf_counter()
    load_kwargs = dict(
        progressbar=True, max_batch_size=1, max_chunk_size=args.max_chunk_size,
    )
    if args.tp:
        load_kwargs.update(tensor_p=True, tp_backend=args.tp_backend,
                           tp_output_device=0, tp_dev_limits={})
    if upd is not None:
        load_kwargs["use_per_device"] = upd
    elif rpd is not None:
        load_kwargs["reserve_per_device"] = rpd
    model.load(**load_kwargs)
    print(f"loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    tokenizer = Tokenizer.from_config(config)
    input_ids = render_prompt(tokenizer, args.prompt_tokens)
    prefill_ids = input_ids[:, :-1]
    n_prefill = prefill_ids.shape[-1]
    print(f"prompt_tokens={input_ids.shape[-1]} prefill={n_prefill} decode={args.decode_tokens}", flush=True)

    block_table = torch.arange(args.cache_size // 256, dtype=torch.int32).unsqueeze(0)

    def run_once(profile_backend=None):
        for t in cache.get_all_tensors():
            if t is not None:
                t.zero_()
        params = {"attn_mode": "flash_attn", "block_table": block_table, "cache": cache}
        model.prefill(prefill_ids, params={**params,
                      "cache_seqlens": torch.zeros(1, dtype=torch.int32)})
        decode_ids = input_ids[:, -1:]
        torch.cuda.synchronize()
        if profile_backend is not None:
            profile_backend.profile_reset()
        start = time.perf_counter()
        toks = []
        for di in range(args.decode_tokens):
            logits = model.forward(decode_ids, params={**params,
                                   "cache_seqlens": torch.full((1,), n_prefill + di, dtype=torch.int32)})
            nt = logits[:, -1].float().argmax(dim=-1)
            toks.append(int(nt[0].item()))
            decode_ids = nt[:, None]
        torch.cuda.synchronize()
        return time.perf_counter() - start, toks

    profile_backend = None
    if args.profile_tp and args.tp:
        profile_backend = model.mp_parent_conn[model.tp_output_device].local_context["backend"]
    for w in range(args.warmups):
        s, _ = run_once()
        print(f"warmup {w+1}: {s:.3f}s = {args.decode_tokens/s:.2f} tok/s", flush=True)
    for r in range(args.repeats):
        s, toks = run_once(profile_backend if r == 0 else None)
        print(f"result {r+1}: {s:.3f}s = {args.decode_tokens/s:.2f} tok/s "
              f"({s/args.decode_tokens*1000:.1f} ms/tok) tokens={toks[:8]}...", flush=True)
        if args.profile_tp and r == 0 and args.tp and profile_backend is not None:
            try:
                backend = profile_backend
                if hasattr(backend, "profile_summary"):
                    backend.profile_on = False
                    summ = backend.profile_summary()
                    n = args.decode_tokens
                    print(f"TP_PROFILE: all_reduce(count={summ['ar_count']} = {summ['ar_count']/n:.1f}/tok, "
                          f"gpu_ms={summ['ar_ms']:.1f} = {summ['ar_ms']/n:.2f}/tok, "
                          f"avg_bytes={summ['ar_bytes']//max(1,summ['ar_count'])}, "
                          f"dtype={summ.get('ar_dtype')}, shape={summ.get('ar_shape')}) "
                          f"barrier(count={summ['bar_count']})", flush=True)
                    for row in summ.get("ar_by_tag", []):
                        avg_us = row["ms"] * 1000 / max(1, row["count"])
                        avg_bytes = row["bytes"] // max(1, row["count"])
                        print(f"  TP_PROFILE_TAG tag={row['tag']} count={row['count']} gpu_ms={row['ms']:.1f} avg_us={avg_us:.1f} avg_bytes={avg_bytes}", flush=True)
                    for row in summ.get("ar_by_shape", []):
                        avg_us = row["ms"] * 1000 / max(1, row["count"])
                        avg_bytes = row["bytes"] // max(1, row["count"])
                        print(f"  TP_PROFILE_SHAPE dtype={row['dtype']} shape={row['shape']} contribution={row['contribution']} count={row['count']} gpu_ms={row['ms']:.1f} avg_us={avg_us:.1f} avg_bytes={avg_bytes}", flush=True)
                    # Tally tp_reduce submodules
                    from collections import Counter
                    tally = Counter()
                    for m in model.mp_parent_conn[model.tp_output_device].local_context["modules"]:
                        for sn in ("attn", "mlp"):
                            sub = getattr(m, sn, None)
                            if sub is None: continue
                            tally[(sn, type(sub).__name__, bool(getattr(sub, "tp_reduce", False)))] += 1
                    for k in sorted(tally):
                        print(f"  {k[0]:<5} {k[1]:<22} tp_reduce={k[2]!s:<5} count={tally[k]}", flush=True)
            except Exception as e:
                print(f"TP_PROFILE: unavailable ({e})", flush=True)


if __name__ == "__main__":
    main()
