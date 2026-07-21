import argparse
import json
import math

import torch


def load_trace(path):
    records = {}
    with open(path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            key = (int(rec["layer"]), rec["event"])
            if "values" not in rec:
                raise ValueError(f"{path}: record {key} has no values")
            records[key] = rec
    return records


def diff_record(a, b):
    av = torch.tensor(a["values"], dtype=torch.float32)
    bv = torch.tensor(b["values"], dtype=torch.float32)
    d = bv - av
    denom = torch.linalg.vector_norm(av).item()
    bnorm = torch.linalg.vector_norm(bv).item()
    dnorm = torch.linalg.vector_norm(d).item()
    cosine = torch.dot(av, bv).item() / max(1e-20, denom * bnorm)
    top_vals, top_idx = torch.topk(d.abs(), k=min(8, d.numel()))
    return {
        "max_abs": float(d.abs().max().item()),
        "mean_abs": float(d.abs().mean().item()),
        "rms": float(math.sqrt(torch.mean(d * d).item())),
        "rel_l2": float(dnorm / max(1e-20, denom)),
        "cosine": float(cosine),
        "top": [(int(i), float(d[int(i)].item()), float(av[int(i)].item()), float(bv[int(i)].item())) for i in top_idx],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--threshold", type=float, default=0.0)
    args = parser.parse_args()

    ref = load_trace(args.reference)
    cand = load_trace(args.candidate)
    common = sorted(set(ref) & set(cand))
    missing_ref = sorted(set(cand) - set(ref))
    missing_cand = sorted(set(ref) - set(cand))
    print(f"records reference={len(ref)} candidate={len(cand)} common={len(common)}")
    if missing_ref:
        print(f"only in candidate: {missing_ref[:10]}")
    if missing_cand:
        print(f"only in reference: {missing_cand[:10]}")

    shown = 0
    first_large = None
    for key in common:
        stats = diff_record(ref[key], cand[key])
        if stats["max_abs"] < args.threshold:
            continue
        layer, event = key
        print(
            f"layer={layer:02d} event={event:<28} "
            f"max_abs={stats['max_abs']:.6g} mean_abs={stats['mean_abs']:.6g} "
            f"rms={stats['rms']:.6g} rel_l2={stats['rel_l2']:.6g} cos={stats['cosine']:.8f}"
        )
        if first_large is None and stats["max_abs"] > args.threshold:
            first_large = (key, stats)
        shown += 1
        if shown >= args.limit:
            break

    if first_large is not None:
        key, stats = first_large
        print(f"FIRST_OVER_THRESHOLD layer={key[0]} event={key[1]} top_diffs=(idx, delta, ref, cand)")
        for row in stats["top"]:
            print(f"  {row}")


if __name__ == "__main__":
    main()
