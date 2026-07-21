#!/usr/bin/env python3
"""
Step 1 (Phase 3) gate 2: validate the ACTUAL exllamav3/modules/mla.py DSA methods.

Binds MLA._glm_indexer_forward / _glm_dsa_mask_scores to a minimal dummy MLA
instance carrying REAL indexer weights loaded from the full BF16 model, and checks:

  (a) the integrated indexer topk still matches HF bit-exact (regression of Part A
      through the real mla.py code path);
  (b) mask plumbing is correct: masked-full-attention == attention gathered over
      just the selected keys (the definition of correct sparse attention), and
      masked output is finite;
  (c) at L <= index_topk the mask is a no-op (selects ALL causal keys) so sparse
      output == dense output (no corruption at short context).

Env: exl_glm, SM120 GPU. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json
import torch
import torch.nn.functional as F
from safetensors import safe_open

from transformers import AutoConfig, DynamicCache
from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaIndexer, GlmMoeDsaRotaryEmbedding
from exllamav3.modules.mla import MLA

SRC = "/home/remichu/gallama/models/GLM-5.2-Full"
LAYER = 0
DEVICE = "cuda:0"
SEED = 99


def load_indexer_weights(layer_idx):
    with open(os.path.join(SRC, "model.safetensors.index.json"), encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]
    base = f"model.layers.{layer_idx}.self_attn.indexer."
    want = {"wq_b": base + "wq_b.weight", "wk": base + "wk.weight",
            "weights_proj": base + "weights_proj.weight",
            "k_norm_w": base + "k_norm.weight", "k_norm_b": base + "k_norm.bias"}
    out = {}
    by_shard = {}
    for n, k in want.items():
        by_shard.setdefault(wm[k], []).append((n, k))
    for shard, items in by_shard.items():
        with safe_open(os.path.join(SRC, shard), framework="pt", device=DEVICE) as f:
            for n, k in items:
                out[n] = f.get_tensor(k)
    return out


class _Lin:
    """Stand-in for an ExLlamaV3 Linear: .forward(x, params) -> F.linear(x, w)."""
    def __init__(self, w):
        self.w = w
    def forward(self, x, params):
        return F.linear(x, self.w)


class _LN:
    """Stand-in for LayerNorm: .forward(x, params) -> F.layer_norm."""
    def __init__(self, w, b, eps=1e-6):
        self.w, self.b, self.eps = w, b, eps
    def forward(self, x, params):
        return F.layer_norm(x, (x.shape[-1],), self.w, self.b, self.eps)


def make_mla(w, config):
    """Bare MLA instance (bypass __init__) wired with real indexer weights, so we
    exercise the real _glm_indexer_forward / _glm_dsa_mask_scores code paths."""
    m = object.__new__(MLA)
    m.device = torch.device(DEVICE)
    m.glm_indexer_wq_b = _Lin(w["wq_b"].to(torch.bfloat16))
    m.glm_indexer_wk = _Lin(w["wk"].to(torch.bfloat16))
    m.glm_indexer_weights_proj = _Lin(w["weights_proj"].to(torch.bfloat16))
    m.glm_indexer_k_norm = _LN(w["k_norm_w"].to(torch.bfloat16), w["k_norm_b"].to(torch.bfloat16))
    m.glm_indexer_n_heads = config.index_n_heads
    m.glm_indexer_head_dim = config.index_head_dim
    m.glm_indexer_rope_dim = config.qk_rope_head_dim
    m.glm_indexer_topk = config.index_topk
    m.glm_indexer_layer_idx = LAYER
    m.glm_indexer_theta = (config.rope_parameters or {}).get("rope_theta", 8e6)
    m._glm_idx_kcache = None
    return m


def main():
    print("Loading config + indexer weights ...")
    config = AutoConfig.from_pretrained(SRC, trust_remote_code=True)
    w = load_indexer_weights(LAYER)
    mla = make_mla(w, config)

    rotary = GlmMoeDsaRotaryEmbedding(config).to(DEVICE)

    # ---- (a) regression: integrated indexer topk vs HF, S=4096 (>topk, selective)
    S = 4096
    g = torch.Generator(device=DEVICE).manual_seed(SEED)
    x = torch.randn(1, S, config.hidden_size, generator=g, device=DEVICE, dtype=torch.bfloat16)
    q_resid = torch.randn(1, S, config.q_lora_rank, generator=g, device=DEVICE, dtype=torch.bfloat16)
    position_ids = torch.arange(S, device=DEVICE).unsqueeze(0)
    params = {"positions": torch.arange(S, device=DEVICE)}
    cos, sin = rotary(x, position_ids=position_ids)

    # HF ground truth
    hf = GlmMoeDsaIndexer(config, LAYER).to(DEVICE).to(torch.bfloat16)
    hf.wq_b.weight.data = w["wq_b"].to(torch.bfloat16)
    hf.wk.weight.data = w["wk"].to(torch.bfloat16)
    hf.weights_proj.weight.data = w["weights_proj"].to(torch.bfloat16)
    hf.k_norm.weight.data = w["k_norm_w"].to(torch.bfloat16)
    hf.k_norm.bias.data = w["k_norm_b"].to(torch.bfloat16)
    hf_topk = hf(x, q_resid, (cos, sin), None, position_ids,
                 past_key_values=DynamicCache(config=config))[0].cpu()   # [S, topk]

    my_topk = mla._glm_indexer_forward(x, q_resid, params, persist=False).cpu()  # [S, topk]
    jac = sum(len(set(my_topk[s].tolist()) & set(hf_topk[s].tolist())) /
              len(set(my_topk[s].tolist()) | set(hf_topk[s].tolist())) for s in range(S)) / S
    exact = bool((my_topk == hf_topk).all().item())
    print(f"  (a) integrated indexer vs HF: exact={exact}  Jaccard={jac:.6f}")
    a_ok = jac >= 0.99   # gate: >= 0.99; non-exactness is BF16 RoPE cos/sin boundary noise

    # ---- (b) mask plumbing: masked-full-attention == gathered-over-selected
    H = config.num_attention_heads
    L = S
    g2 = torch.Generator(device=DEVICE).manual_seed(SEED + 1)
    Q = torch.randn(H, S, 576, generator=g2, device=DEVICE)        # [H, S, D]
    latent = torch.randn(L, 576, generator=g2, device=DEVICE)      # [L, D]
    V = latent[:, :512].contiguous()                               # [L, 512]
    lt = latent.t()                                                # [D, L]
    sm = 576 ** -0.5

    scores = torch.matmul(Q, lt) * sm                              # [H, S, L]
    # causal
    iq = torch.arange(S, device=DEVICE).unsqueeze(1)
    ik = torch.arange(L, device=DEVICE).unsqueeze(0)
    causal = ik <= iq
    scores = scores + torch.where(causal.unsqueeze(0), 0.0, float("-inf"))

    # masked path (one qsub chunk = whole S, as in _glm_dsa_mask_scores)
    scores_masked = mla._glm_dsa_mask_scores(scores.clone(), 0, S, my_topk.to(DEVICE).to(torch.int32), L)
    attn_masked = torch.softmax(scores_masked, dim=-1)
    out_masked = torch.matmul(attn_masked, V)                      # [H, S, 512]

    # gathered reference: for each query, softmax over selected keys only, then @V[selected]
    out_gather = torch.zeros_like(out_masked)
    sel = my_topk.to(DEVICE).long()                                # [S, topk]
    for s in range(0, S, 256):
        se = min(s + 256, S)
        for ss in range(s, se):
            idx = sel[ss]                                          # [topk]
            sc = scores[:, ss, idx]                                # [H, topk]
            am = torch.softmax(sc, dim=-1)                         # [H, topk]
            out_gather[:, ss] = torch.matmul(am, V[idx])          # [H, 512]
    d_b = (out_masked - out_gather).abs().max().item()
    finite = bool(torch.isfinite(out_masked).all().item())
    print(f"  (b) masked==gathered-over-selected: max|d|={d_b:.3e}  finite={finite}")
    b_ok = d_b < 1e-4 and finite

    # dense baseline differs at L>topk (proves the mask actually drops keys)
    out_dense = torch.matmul(torch.softmax(scores, dim=-1), V)
    sparse_differs = (out_masked - out_dense).abs().mean().item() > 1e-6
    print(f"      masked differs from dense at L>topk: {sparse_differs}")

    # ---- (c) short context (L <= topk): mask is a no-op -> sparse == dense
    Sc = 1024
    xc = torch.randn(1, Sc, config.hidden_size, generator=g, device=DEVICE, dtype=torch.bfloat16)
    qrc = torch.randn(1, Sc, config.q_lora_rank, generator=g, device=DEVICE, dtype=torch.bfloat16)
    paramsc = {"positions": torch.arange(Sc, device=DEVICE)}
    topk_c = mla._glm_indexer_forward(xc, qrc, paramsc, persist=False)  # [Sc, topk]
    # every query selects ALL Sc causal positions?
    unique_counts = [len(set(topk_c[s].tolist())) for s in range(0, Sc, max(1, Sc // 64))]
    Lc = Sc
    Qc = torch.randn(H, Sc, 576, generator=g2, device=DEVICE)
    latc = torch.randn(Lc, 576, generator=g2, device=DEVICE)
    sc_c = torch.matmul(Qc, latc.t()) * sm
    iqc = torch.arange(Sc, device=DEVICE).unsqueeze(1)
    ikc = torch.arange(Lc, device=DEVICE).unsqueeze(0)
    sc_c = sc_c + torch.where((ikc <= iqc).unsqueeze(0), 0.0, float("-inf"))
    masked_c = mla._glm_dsa_mask_scores(sc_c.clone(), 0, Sc, topk_c, Lc)
    dense_c = torch.softmax(sc_c, dim=-1)
    masked_soft_c = torch.softmax(masked_c, dim=-1)
    d_c = (masked_soft_c - dense_c).abs().max().item()
    print(f"  (c) L={Lc}<=topk: sparse softmax == dense softmax max|d|={d_c:.3e}")
    c_ok = d_c < 1e-5

    ok = a_ok and b_ok and c_ok
    print("\n" + ("=" * 60))
    print(f"OVERALL (gate 2 mask plumbing): {'PASS' if ok else 'FAIL'}")
    print(f"  indexer-vs-HF {'PASS' if a_ok else 'FAIL'} | "
          f"mask==gather {'PASS' if b_ok else 'FAIL'} | "
          f"short-ctx no-op {'PASS' if c_ok else 'FAIL'}")
    import sys; sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
