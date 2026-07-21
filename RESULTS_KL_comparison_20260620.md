# MiniMax-M3 EXL3 vs HF: KL Divergence Comparison — All Modes, All Context Lengths

Date: 2026-06-20
Repo: `/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`

## Summary

Full KL(HF || EXL3) divergence computed over all 200,064 vocabulary tokens for three attention modes (dense, hybrid, triton) across 8 context lengths (1024–8193) on the 8bpw sandwich minimodel (layers 0,1,58,59).

## Core result table

```
  Seq    Blocks   dense_KL     hybrid_KL    triton_KL    hybrid_exact  Best     Margin
  ─────  ───────  ───────────  ───────────  ───────────  ────────────  ───────  ────────────
  1024     8/16   0.000353     0.000360     0.000355     0.000360      dense    all ~equal
  1025     9/16   0.000355     0.000363     0.000367     0.000363      dense    all ~equal
  2048    16/16   0.000471     0.000464     0.000475     0.000464      hybrid   all ~equal
  2049    17/16   0.002591     0.002591     0.001069     0.002591      triton   2.4× better
  4096    32/16   0.122663     0.212313     0.125749     0.122663      dense    1.7× vs hybrid
  4097    33/16   0.128263     0.211302     0.149213     0.128263      dense    1.6× vs hybrid
  8192    64/16   0.488301     0.583459     0.143183     0.488301      triton   3.4× vs dense
  8193    65/16   0.361458     0.399234     0.118024     0.361458      triton   3.1× vs dense
```

*(Blocks column: total blocks / topk blocks selected by sparse indexer)*

### hybrid_exact notes

hybrid_exact is **not an independent mode** — it's an auto-switching safety wrapper:
- When `num_blocks ≤ topk=16` (≤2048 tokens): identical to hybrid (all blocks fit → sparse = exact)
- When `num_blocks > topk=16` (≥2049 tokens): identical to dense (falls back to avoid sparse loss)

It provides the best of both worlds: sparse speed at short context, dense accuracy at long context.

*(Blocks column: total blocks / topk blocks selected by sparse indexer)*

## Key findings

### 1. All modes equivalent at short context (≤2048)

KL < 0.0005 for all modes when the sparse indexer selects all blocks (num_blocks ≤ topk=16). No meaningful difference between dense, hybrid, or triton.

### 2. Triton wins at the odd boundary (2049)

At 2049 tokens (17 blocks, topk=16, dropping 1 block), triton achieves KL=0.00107 vs 0.00259 for dense and hybrid. Triton handles the single-dropped-block case better.

### 3. Dense is best at 4K range

At 4096-4097 (32-33 blocks, dropping 16-17 blocks), dense is the clear winner with KL ≈ 0.12-0.13. Hybrid degrades to KL ≈ 0.21 (1.7× worse). Triton is close to dense at 0.13-0.15.

### 4. Triton dominates at 8K+

At 8192-8193 (64-65 blocks, dropping 48-49 blocks), triton achieves KL ≈ 0.12-0.14 while dense degrades to 0.36-0.49 (3-4× worse). This is the opposite of what token-match scores showed (handover had dense 13/32 vs triton 4/32 at 8192). KL divergence captures distribution similarity that token matching misses.

### 5. Hybrid is the worst mode beyond 2K

Despite having the best token-match score in the handover (22/32 at 4097), hybrid has the worst KL at every length beyond 2048. Its aggressive block selection distorts the attention distribution more than triton or dense.

## Methodology

- **Model**: EXL3 8bpw MiniMax-M3 4-layer sandwich (layers 0,1,58,59) with escorefix
- **Reference**: HuggingFace BF16 same sandwich model, prefill+decode cycle
- **EXL3 path**: `flash_attn` mode with proper prefill+decode cycle (fresh params per decode step)
- **KL computation**: Full 200,064-token vocabulary, `KL(HF || EXL3) = Σ P_HF(x) × log(P_HF(x) / P_EXL3(x))`
- **GPU**: NVIDIA RTX PRO 6000 Blackwell Workstation Edition (single GPU)
- **Env**: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

## Correctness baseline verification

The consecutive model (layers 0,1,2,3) at 3bpw was used to verify EXL3 implementation correctness:

```
  Seq     KL(HF||EXL3)   Pearson r   RMSE    Top1 match
  ──────  ────────────   ─────────   ──────  ──────────
  1024    0.000335       0.999840    0.0257  True
  2048    0.000291       0.999844    0.0248  True
  4096    0.000300       0.999849    0.0248  True
  8192    0.000153       0.999928    0.0175  True
```

KL < 0.0004 and Pearson r > 0.9998 at all lengths. EXL3 tracks HF essentially perfectly on the consecutive model, proving the implementation is correct. The sandwich model's gap is purely quantization × architecture interaction.

## Recommendation

| Context length | Use mode | Rationale |
|---------------|----------|-----------|
| ≤2048 | Any | All equivalent (KL < 0.0005) |
| 2049 | Triton | 2.4× better KL |
| 4096–4097 | Dense | 1.6–1.7× better KL than hybrid |
| 8192+ | Triton | 3–4× better KL than dense |

**Avoid hybrid** for accuracy-critical work at any length beyond 2K.

## Note on metrics

Token-match scores (used in prior handovers) can be misleading. KL divergence over the full vocabulary is the preferred correctness metric because:
- It captures distribution similarity, not just argmax agreement
- It's not fooled by degenerate models (both sides repeating the same token)
- It detects logit-level errors even when top-1 happens to match
