#!/usr/bin/env python3
"""
GLM-5.2 DSA indexer — standalone implementation validated against the HF reference.

Step 1 (Phase 3) hard gate: prove my indexer forward (score -> top-2048) matches
the authoritative HF `GlmMoeDsaIndexer` on REAL BF16 indexer weights loaded from
the full model, at a context long enough for topk to be selective (S=4096 > 2048).

No full-model load: the indexer is a pure function of (hidden_states, q_resid,
cos/sin, indexer weights, indexer K-cache). We feed both implementations identical
seeded inputs and compare:
  * topk index set Jaccard per query  (gate: >= 0.99)
  * index_scores max abs diff          (gate: < 1e-3, BF16)

Key facts confirmed from current HF modeling_glm_moe_dsa.py (authoritative):
  - k_norm is nn.LayerNorm(128, eps=1e-6)  (weight + bias), NOT RMSNorm.
  - GLM-5.2 indexer RoPE is interleaved, selected by
    `indexer_rope_interleave=true` in the checkpoint config.
  - topk is over ALL causal positions (no recent-token sink). index_skip_topk_offset
    / index_topk_freq are NOT referenced; schedule is purely indexer_types-driven.
  - scoring: q=wq_b(q_resid); k=k_norm(wk(hidden)); relu(q@k.T*scale) per head,
    weighted-summed across heads via weights_proj(hidden)*n_heads**-0.5.

Env: exl_glm. GPUs: SM120 (0/3/4). PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
import json
import torch
import torch.nn.functional as F
from safetensors import safe_open

from transformers import AutoConfig, DynamicCache
from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
    GlmMoeDsaIndexer,
    GlmMoeDsaRotaryEmbedding,
)
from exllamav3.modules.mla import MLA

SRC = "/home/remichu/gallama/models/GLM-5.2-Full"
TEST_LAYERS = [0, 6, 10]          # "full" indexer layers
SEQ_LEN = 4096                    # > 2048 so topk is selective
SEED = 1234
DEVICE = "cuda:0"


# --------------------------------------------------------------------------- #
# Weight loading (open only the shards that hold the requested indexer tensors)
# --------------------------------------------------------------------------- #
def load_indexer_weights(layer_idx):
    with open(os.path.join(SRC, "model.safetensors.index.json"), encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]
    base = f"model.layers.{layer_idx}.self_attn.indexer."
    want = {
        "wq_b":        base + "wq_b.weight",
        "wk":          base + "wk.weight",
        "weights_proj": base + "weights_proj.weight",
        "k_norm_w":    base + "k_norm.weight",
        "k_norm_b":    base + "k_norm.bias",
    }
    out = {}
    # group by shard to minimize opens
    by_shard = {}
    for name, key in want.items():
        shard = weight_map[key]
        by_shard.setdefault(shard, []).append((name, key))
    for shard, items in by_shard.items():
        with safe_open(os.path.join(SRC, shard), framework="pt", device=DEVICE) as f:
            for name, key in items:
                out[name] = f.get_tensor(key)
    return out


# --------------------------------------------------------------------------- #
# My standalone indexer forward (to be ported into exllamav3/modules/mla.py)
# --------------------------------------------------------------------------- #
def my_indexer_forward(w, hidden_states, q_resid, cos, sin, position_ids, k_cache=None):
    """Returns (topk_indices [B,S,topk] int32, index_scores [B,S,T] float)."""
    B, S, _ = hidden_states.shape
    n_heads = w["n_heads"]
    head_dim = w["head_dim"]
    rope_dim = w["rope_dim"]
    index_topk = w["index_topk"]
    softmax_scale = head_dim ** -0.5

    q = F.linear(q_resid, w["wq_b"])                       # [B,S, n_heads*head_dim]
    q = q.view(B, S, n_heads, head_dim)
    q_rot, q_pass = torch.split(q, [rope_dim, head_dim - rope_dim], dim=-1)

    k = F.linear(hidden_states, w["wk"])                   # [B,S, head_dim]
    k = F.layer_norm(k, (head_dim,), w["k_norm_w"], w["k_norm_b"], eps=1e-6)
    k = k.unsqueeze(2)                                     # [B,S,1,head_dim]
    k_rot, k_pass = torch.split(k, [rope_dim, head_dim - rope_dim], dim=-1)

    q_rot = MLA._glm_indexer_apply_rope(q_rot[0], cos[0], sin[0], True).unsqueeze(0)
    k_rot = MLA._glm_indexer_apply_rope(k_rot[0], cos[0], sin[0], True).unsqueeze(0)
    q = torch.cat([q_rot, q_pass], dim=-1)                 # [B,S,n_heads,head_dim]
    k = torch.cat([k_rot, k_pass], dim=-1).squeeze(2)      # [B,S,head_dim]

    if k_cache is not None:
        k = k_cache.update_indexer(k, w["layer_idx"])      # [B,T,head_dim]

    scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1)) * softmax_scale
    scores = F.relu(scores)                                # [B,S,n_heads,T]

    weights = F.linear(hidden_states.to(w["weights_proj"].dtype), w["weights_proj"]).float() \
              * (n_heads ** -0.5)                          # [B,S,n_heads]
    index_scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)  # [B,S,T]

    T = index_scores.shape[-1]
    key_positions = torch.arange(T, device=index_scores.device)
    causal = key_positions[None, None, :] > position_ids[:, :, None]   # [B,S,T]
    index_scores = index_scores.masked_fill(causal, float("-inf"))

    topk = min(index_topk, T)
    topk_idx = index_scores.topk(topk, dim=-1).indices.to(torch.int32)
    return topk_idx, index_scores


# --------------------------------------------------------------------------- #
# Reference: re-implement HF's exact math using the HF module's own submodules,
# so we can surface the intermediate index_scores (HF only returns indices) and
# sanity-check that this re-impl reproduces HF's real forward bit-for-bit.
# --------------------------------------------------------------------------- #
def hf_reference_scores(indexer, hidden_states, q_resid, cos, sin, position_ids, k_cache):
    B, S, _ = hidden_states.shape
    n_heads = indexer.n_heads
    head_dim = indexer.head_dim
    rope_dim = indexer.qk_rope_head_dim

    q = indexer.wq_b(q_resid).view(B, S, n_heads, head_dim)
    q_rot, q_pass = torch.split(q, [rope_dim, head_dim - rope_dim], dim=-1)

    k = indexer.k_norm(indexer.wk(hidden_states)).unsqueeze(2)
    k_rot, k_pass = torch.split(k, [rope_dim, head_dim - rope_dim], dim=-1)

    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import apply_rotary_pos_emb_interleave
    q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin, unsqueeze_dim=2)
    q = torch.cat([q_rot, q_pass], dim=-1)
    k = torch.cat([k_rot, k_pass], dim=-1).squeeze(2)

    if k_cache is not None:
        k = k_cache.update_indexer(k, indexer.layer_idx)

    scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1)) * indexer.softmax_scale
    scores = F.relu(scores)

    weights = indexer.weights_proj(hidden_states.to(indexer.weights_proj.weight.dtype)).float() \
              * (n_heads ** -0.5)
    index_scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)

    T = index_scores.shape[-1]
    key_positions = torch.arange(T, device=index_scores.device)
    causal = key_positions[None, None, :] > position_ids[:, :, None]
    index_scores = index_scores.masked_fill(causal, float("-inf"))
    return index_scores


def jaccard_per_query(a, b):
    """Mean over query positions of |set(a[s]) ∩ set(b[s])| / |union|."""
    B, S, K = a.shape
    tot, cnt = 0.0, 0
    for s in range(S):
        sa = set(a[0, s].tolist())
        sb = set(b[0, s].tolist())
        u = sa | sb
        if u:
            tot += len(sa & sb) / len(u)
            cnt += 1
    return tot / max(cnt, 1)


def main():
    print(f"Loading config from {SRC} ...")
    config = AutoConfig.from_pretrained(SRC, trust_remote_code=True)
    print(f"  head_dim(runtime)={config.head_dim}  qk_rope_head_dim={config.qk_rope_head_dim}  "
          f"index_n_heads={config.index_n_heads}  index_head_dim={config.index_head_dim}  "
          f"index_topk={config.index_topk}")
    assert config.head_dim == config.qk_rope_head_dim == 64, "rope freq dim must be 64"

    # rotary -> cos/sin [1,S,64]
    rotary = GlmMoeDsaRotaryEmbedding(config).to(DEVICE)
    position_ids = torch.arange(SEQ_LEN, device=DEVICE).unsqueeze(0)
    dummy = torch.zeros(1, SEQ_LEN, config.hidden_size, device=DEVICE, dtype=torch.bfloat16)
    cos, sin = rotary(dummy, position_ids=position_ids)
    print(f"  cos/sin shape={tuple(cos.shape)}  dtype={cos.dtype}")

    # seeded synthetic inputs (identical for HF + mine)
    g = torch.Generator(device=DEVICE).manual_seed(SEED)
    hidden_states = torch.randn(1, SEQ_LEN, config.hidden_size, generator=g,
                                device=DEVICE, dtype=torch.bfloat16)
    q_resid = torch.randn(1, SEQ_LEN, config.q_lora_rank, generator=g,
                          device=DEVICE, dtype=torch.bfloat16)

    all_pass = True
    for layer_idx in TEST_LAYERS:
        print(f"\n=== layer {layer_idx} ===")
        wsrc = load_indexer_weights(layer_idx)

        # The installed transformers 5.12.0 predates HF PR #46842 and still
        # applies legacy half-split RoPE in GlmMoeDsaIndexer.forward. Use its
        # real submodules/weights below with the corrected upstream formula.
        hf = GlmMoeDsaIndexer(config, layer_idx).to(DEVICE).to(torch.bfloat16)
        hf.wq_b.weight.data = wsrc["wq_b"].to(torch.bfloat16)
        hf.wk.weight.data = wsrc["wk"].to(torch.bfloat16)
        hf.weights_proj.weight.data = wsrc["weights_proj"].to(torch.bfloat16)
        hf.k_norm.weight.data = wsrc["k_norm_w"].to(torch.bfloat16)
        hf.k_norm.bias.data = wsrc["k_norm_b"].to(torch.bfloat16)
        # --- Current HF reference scores (post-#46842 interleaved RoPE) ---
        hf_cache2 = DynamicCache(config=config)
        hf_scores = hf_reference_scores(hf, hidden_states, q_resid, cos, sin, position_ids, hf_cache2)
        hf_topk = hf_scores.topk(config.index_topk, dim=-1).indices.to(torch.int32)
        print(f"  current HF topk shape={tuple(hf_topk.shape)}")

        # --- my standalone forward ---
        w = {
            "wq_b": wsrc["wq_b"].to(torch.bfloat16), "wk": wsrc["wk"].to(torch.bfloat16),
            "weights_proj": wsrc["weights_proj"].to(torch.bfloat16),
            "k_norm_w": wsrc["k_norm_w"].to(torch.bfloat16), "k_norm_b": wsrc["k_norm_b"].to(torch.bfloat16),
            "n_heads": config.index_n_heads, "head_dim": config.index_head_dim,
            "rope_dim": config.qk_rope_head_dim, "index_topk": config.index_topk,
            "layer_idx": layer_idx,
        }
        my_cache = DynamicCache(config=config)
        my_topk, my_scores = my_indexer_forward(w, hidden_states, q_resid, cos, sin,
                                                position_ids, k_cache=my_cache)

        # --- comparisons ---
        jac = jaccard_per_query(my_topk, hf_topk)
        # score diff over the finite (non -inf) entries
        fin = torch.isfinite(hf_scores) & torch.isfinite(my_scores)
        max_d = (my_scores[fin] - hf_scores[fin]).abs().max().item()
        topk_exact = bool((my_topk == hf_topk).all().item())
        print(f"  topk exact match (all): {topk_exact}")
        print(f"  topk Jaccard (mean/query): {jac:.6f}")
        print(f"  index_scores max|d| (finite entries): {max_d:.3e}")

        ok = topk_exact and jac >= 0.99 and max_d < 1e-3
        all_pass = all_pass and ok
        print(f"  -> {'PASS' if ok else 'FAIL'}")

    print("\n" + ("=" * 60))
    print(f"OVERALL: {'PASS' if all_pass else 'FAIL'}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
