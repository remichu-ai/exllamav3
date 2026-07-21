#!/usr/bin/env python
"""
F7_graph MoE graph-safety investigation: measure how much the routed-MoE
prefill MLP actually depends on the capture-hostile Python expert loop.

The blocker (block_sparse_mlp.py:883) is `expert_count.tolist()` + the Python
per-expert loop at :929. The fused exl3_moe kernel (:888) handles up to
TEMP_ROWS_FUSED=128 tokens per expert in ONE capturable launch; the Python loop
only handles OVERFLOW (experts with >128 assigned tokens, line 932
`if count <= min_rows: continue`).

This probe measures, at realistic prefill chunk sizes, the per-expert token
count distribution: how many experts overflow 128, and how many tokens they
represent.

NOTE: the mini-4layer model has first_k_dense_replace=3 so its ONLY MoE layer
(layer 3) IS the last KV module, and GLM prefill skips the MLP on the last KV
module (transformer.py:318 `if params.get("prefill"): return x`). So the mini
model shows ZERO MoE prefill calls. Use the medium10 model
(GLM-5.2-exl3-2.25bpw-idx6.0-medium10) instead: 10 layers, first_k_dense_replace=3
=> 7 MoE layers, of which 6 are NOT the last KV module and run their MLP during
prefill. That is representative of the full 78-layer model (75 MoE layers, 74
run MLP during prefill).

Usage (medium10 on a single 6000 Pro):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \\
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \\
  GLM_MLA_MODE=latent GLM_DSA_SPARSE=0 GLM_MLA_ABSORBED=0 \\
  <python> GLM/probe_f7_moe_overflow.py \\
    -m /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0-medium10 \\
    -L 8192 --max_chunk 2048 --reserve_per_device 60
"""
from __future__ import annotations
import argparse
import torch

from exllamav3.architecture.glm5_moe_dsa import GlmMoeDsaModel  # noqa
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP, TEMP_ROWS_FUSED
from exllamav3.generator.sampler import GreedySampler

MINI_IDX6 = "/mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-mini-4layer-idx6"
PAGE = 256


def build_long_prompt(tokenizer, n):
    base = "The quick brown fox jumps over the lazy dog. " * 4
    ids = tokenizer.encode(base, encode_special_tokens=True)
    reps = max(1, (n + ids.shape[1] - 1) // ids.shape[1])
    return ids.repeat(1, reps)[:, :n].contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", default=MINI_IDX6)
    ap.add_argument("-L", "--ctx", type=int, default=8192)
    ap.add_argument("--max_chunk", type=int, default=2048)
    ap.add_argument("--reserve_per_device", type=float, default=8.0)
    args = ap.parse_args()

    print("=" * 74)
    print("F7_graph MoE overflow probe")
    print(f"model: {args.model_dir}  ctx={args.ctx}  max_chunk={args.max_chunk}")
    print(f"TEMP_ROWS_FUSED = {TEMP_ROWS_FUSED}")
    print("=" * 74)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    cache_total = ((args.ctx + args.max_chunk + PAGE - 1) // PAGE) * PAGE
    cache = Cache(model, max_num_tokens=cache_total, layer_type=CacheLayer_fp16)
    model.load(progressbar=False, autosplit_no_forward=True,
               reserve_per_device=args.reserve_per_device)

    # Find BlockSparseMLP layers. They live as TransformerBlock.mlp (not in the
    # top-level modules walk for some architectures), so search via .mlp attrs.
    bsm_layers = []
    for m in model.modules:
        mlp = getattr(m, "mlp", None)
        if isinstance(mlp, BlockSparseMLP):
            bsm_layers.append(mlp)
    num_experts = bsm_layers[0].num_experts
    top_k = bsm_layers[0].num_experts_per_tok
    print(f"[load] {len(bsm_layers)} BlockSparseMLP layer(s); "
          f"num_experts={num_experts} top_k={top_k} "
          f"f_threshold={bsm_layers[0].f_threshold}")

    tokenizer = Tokenizer.from_config(config)
    input_ids = build_long_prompt(tokenizer, args.ctx)
    print(f"[prompt] {input_ids.shape[1]} tokens\n")

    # Capture every expert_count bincount call by globally wrapping torch.bincount.
    # The MoE forward calls torch.bincount(flat_expert_local, minlength=E+1) where
    # E = num_local_experts; the result length is E+1. We record any 1D call whose
    # minlength/output length is num_experts(+1).
    #
    # IMPORTANT: GLM prefill sets params["prefill"]=True only on the LAST KV
    # module, which makes TransformerBlock return early AFTER attention (skipping
    # MLP). All OTHER layers run their MLP normally during prefill. So to measure
    # the real prefill MoE distribution we must run a REAL prefill (prefill_ls /
    # model.prefill), not forward_ls (which is the decode path with no prefill
    # flag -> MLP runs but at decode semantics). We drive a real chunked prefill
    # via the Generator and capture bincount calls during it.
    samples = []  # (result_length, counts_list)
    real_bincount = torch.bincount

    def counting_bincount(x, minlength=None):
        result = real_bincount(x, minlength=minlength)
        # expert_count has length num_experts or num_experts+1 (sentinel).
        if x.dim() == 1 and x.numel() and result.numel() in (num_experts, num_experts + 1):
            samples.append((result.numel(), result.cpu().tolist()))
        return result

    torch.bincount = counting_bincount
    try:
        gen = Generator(model=model, cache=cache, tokenizer=tokenizer,
                        max_chunk_size=args.max_chunk)
        job = Job(input_ids=input_ids, max_new_tokens=1, sampler=GreedySampler())
        gen.enqueue(job)
        while gen.num_remaining_jobs():
            gen.iterate()
        torch.cuda.synchronize()
    finally:
        torch.bincount = real_bincount

    if not samples:
        print("!! no expert_count samples captured (routing path may differ)")
        return

    # Separate prefill (large) from decode (small) samples by total assignments.
    # Prefill chunk C with top_k: total assignments per layer = C * top_k.
    # Decode: 1 * top_k. expert_count sums to C*top_k for prefill.
    prefill_samples = []
    decode_samples = []
    for length, counts in samples:
        total = sum(counts)
        if total > 2 * top_k:  # prefill (chunk > 2 tokens)
            prefill_samples.append((length, counts))
        else:
            decode_samples.append((length, counts))

    print(f"captured {len(samples)} bincount calls: "
          f"{len(prefill_samples)} prefill, {len(decode_samples)} decode\n")

    def report(label, subset):
        if not subset:
            print(f"{label}: no samples")
            return
        max_count = max(max(c) for _, c in subset)
        # Per-sample overflow stats.
        tot_ovf_experts = 0
        tot_ovf_tokens = 0
        tot_tokens = 0
        per_sample_max = []
        for _, counts in subset:
            real_counts = counts[:-1] if len(counts) == num_experts + 1 else counts
            tot_tokens += sum(real_counts)
            ovf = [x for x in real_counts if x > TEMP_ROWS_FUSED]
            tot_ovf_experts += len(ovf)
            tot_ovf_tokens += sum(ovf)
            per_sample_max.append(max(real_counts))
        pct = 100.0 * tot_ovf_tokens / max(tot_tokens, 1)
        avg_max = sum(per_sample_max) / len(per_sample_max)
        print(f"{label}: {len(subset)} samples")
        print(f"  max tokens assigned to a single expert (over all samples): {max_count}")
        print(f"  avg of per-sample max: {avg_max:.1f}")
        print(f"  total expert-slots over {TEMP_ROWS_FUSED}: {tot_ovf_experts}")
        print(f"  total tokens in overflow experts: {tot_ovf_tokens} / {tot_tokens} "
              f"({pct:.2f}%)")

    report("PREFILL chunks", prefill_samples)
    print()
    report("DECODE tokens", decode_samples)

    # Verdict based on prefill (the path we want to graph).
    if prefill_samples:
        overall_ovf = sum(sum(x for x in c[:-1] if x > TEMP_ROWS_FUSED)
                          for _, c in prefill_samples)
        overall_tot = sum(sum(c[:-1]) for _, c in prefill_samples)
        pct = 100.0 * overall_ovf / max(overall_tot, 1)
        overall_max = max(max(c[:-1]) for _, c in prefill_samples)
        print(f"\noverall prefill: {overall_ovf}/{overall_tot} tokens ({pct:.2f}%) "
              f"in overflow; max single-expert count = {overall_max}")

        if overall_max <= TEMP_ROWS_FUSED:
            print(f"\nVERDICT: NO overflow at any chunk (max {overall_max} <= {TEMP_ROWS_FUSED}).")
            print("The fused exl3_moe kernel handles 100% of prefill MoE work; the Python")
            print("expert loop at :929 is a pure no-op. ONLY the unconditional .tolist() at")
            print(":883 blocks capture. => Graph-safety is a ONE-LINE gate: skip the .tolist")
            print("+ loop when no expert overflows (or always, if we trust the kernel cap).")
        elif pct < 1.0:
            print(f"\nVERDICT: overflow < 1% (max {overall_max}). Near-no-op Python loop.")
            print("=> NARROW path: raise TEMP_ROWS_FUSED to the observed max (resize the")
            print("FusedBuffers) so the fused kernel covers everything, OR gate the .tolist")
            print("+ loop on overflow existence. Small change.")
        elif pct < 10.0:
            print(f"\nVERDICT: moderate overflow ({pct:.1f}%, max {overall_max}).")
            print("=> Raise the buffer cap + verify the kernel handles >128 tiles, or")
            print("extend the fused kernel. Moderate change.")
        else:
            print(f"\nVERDICT: substantial overflow ({pct:.1f}%).")
            print("=> The fused kernel must iterate over >128-token expert tiles. Larger.")

    try:
        for mm in model.modules:
            mm.unload()
    except Exception:
        pass


if __name__ == "__main__":
    main()
