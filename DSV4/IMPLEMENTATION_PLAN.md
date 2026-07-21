# DeepSeek-V4-Flash — ExLlamaV3 Bring-Up Plan

Status: planning / pre-implementation. Tracked under `DSV4/` (separate from the `GLM/` and root MiniMax-M3 work, per repo convention). Update `DSV4/experiment_result.md` once runs begin.

Model: `DeepSeek-V4-Flash` — `model_type: deepseek_v4`, `architectures: ["DeepseekV4ForCausalLM"]`.
284B total / 13B activated MoE, 1M context, EXL3 4.0bpw (~136 GB).

Source checkpoint: `/mnt/nvme2n1/gallama2/models/DeepSeek-V4-Flash-exl3 ` (**note the literal trailing space in the dir name — `mv` it off first**).

---

## 0. TL;DR

DeepSeek-V4 is a brand-new architecture with four mechanisms ExLlamaV3 does not have: **mHC** (hyper-connections), **HCA** (heavily-compressed attention), **CSA** (sparse/indexed attention), and a **grouped MLA output projection**. Crucially, a complete **reference implementation already exists locally** in the local-inference-lab vLLM fork at `/mnt/nvme2n1/gallama2/work/vllm-local-inference-lab/vllm/models/deepseek_v4/`. Two of the four new pieces (mHC, MoE routing) are near-direct ports; the EXL3 checkpoint format already loads on existing infra; and the CSA indexer is structurally identical to the GLM-5.2 indexer ExLlamaV3 already implements. The one genuinely new piece of ExLlamaV3 infrastructure is the **HCA compressed KV cache**.

---

## 1. Architecture specification (from `config.json` + weight names)

### 1.1 Global config (`models/DeepSeek-V4-Flash-exl3 /config.json`)

| Field | Value | Notes |
|---|---|---|
| `model_type` / `architectures` | `deepseek_v4` / `DeepseekV4ForCausalLM` | registration key |
| `hidden_size` | 4096 | |
| `num_hidden_layers` | 43 | |
| `vocab_size` | 129280 | DeepSeek BPE |
| `num_attention_heads` | 64 | MLA |
| `num_key_value_heads` | 1 | latent KV (MQA-style) |
| `head_dim` | 512 | = 448 NoPE + 64 RoPE |
| `qk_rope_head_dim` | 64 | decoupled RoPE dim |
| `q_lora_rank` | 1024 | MLA query lora |
| `o_lora_rank` | 1024 | MLA output lora |
| `o_groups` | 8 | **grouped output projection** |
| `rms_norm_eps` | 1e-6 | |
| `hc_mult` | 4 | mHC expansion factor |
| `hc_eps` | 1e-6 | mHC mix/sinkhorn eps |
| `hc_sinkhorn_iters` | 20 | mHC Sinkhorn iterations |
| `index_head_dim` / `index_n_heads` / `index_topk` | 128 / 64 / 512 | CSA indexer |
| `num_hash_layers` | 3 | layers using deterministic `tid2eid` routing |
| `n_routed_experts` / `n_shared_experts` / `num_experts_per_tok` | 256 / 1 / 6 | MoE |
| `moe_intermediate_size` | 2048 | per-expert |
| `scoring_func` / `topk_method` / `routed_scaling_factor` | `sqrtsoftplus` / `noaux_tc` / 1.5 | MoE routing |
| `swiglu_limit` | 10.0 | SwiGLU output clamp |
| `sliding_window` | 128 | local window |
| `num_nextn_predict_layers` | 1 | NextN/MTP draft head |
| `rope_theta` / `compress_rope_theta` | 10000 / 160000 | per-layer-type RoPE base |
| `rope_scaling` | yarn, factor 16, orig 65536, beta_fast 32 / beta_slow 1 | |
| `max_position_embeddings` | 1048576 | 1M |
| `compress_ratios` | `[0,0,(4,128)×20,0]` (43 entries) | per-layer HCA/CSA selection |
| quant | EXL3, 4.0 bits, head_bits 6, codebook mcg, version 0.0.43 | matches this fork |

### 1.2 Per-layer weight map (from `model.safetensors.index.json`)

All 43 layers share MLA + MoE + mHC; `compress_ratio` selects which attention variant runs.

**Always present (43×):**
- `attn.wq_a`, `attn.wq_b` — MLA query (down/up)
- `attn.wkv` — latent KV projection
- `attn.q_norm`, `attn.kv_norm` — MLA RMSNorms
- `attn.wo_a.0..7` (8 groups) + `attn.wo_b` — **grouped output projection**
- `attn.attn_sink` — attention sink
- `attn_norm`, `ffn_norm` — block norms
- `hc_attn_{base,fn,scale}`, `hc_ffn_{base,fn,scale}` — **mHC** params (per attn + per ffn)
- `ffn.experts.E.{w1,w2,w3}` (256×), `ffn.shared_experts.{w1,w2,w3}`, `ffn.gate.weight`
- `ffn.gate.bias` (40×), `ffn.gate.tid2eid` (3× — deterministic routing on the first `num_hash_layers`)

**HCA compressor (41×, layers with `compress_ratio > 1`):**
- `attn.compressor.{wkv, wgate, norm, ape}` — learned KV compression (merge `ratio` tokens → 1)

**CSA indexer (21×, layers with `compress_ratio == 4`):**
- `attn.indexer.wq_b`, `attn.indexer.weights_proj`
- `attn.indexer.compressor.{wkv, wgate, norm, ape}` — the indexer's own compressor

**Top-level:**
- `embed.weight` (fp16)
- `head.{norm, suh, svh, mcg, trellis}` — EXL3-quantized lm_head + final norm
- `head.hc_head_{base,fn,scale}` — mHC at the output head

### 1.3 Per-layer attention selection (matches vLLM `attention.py:220-374`)

| `compress_ratio` | layers | attention variant |
|---|---|---|
| 0 | 0, 1, 42 | plain dense MLA |
| 128 | ~20 layers | MLA + **HCA compressor** (heavily compressed) |
| 4 | ~20 layers | MLA + HCA compressor + **CSA indexer** (sparse top-512) |

---

## 2. EXL3 loading — already supported (no work)

The checkpoint uses the EXL3 packed format (`suh`/`svh`/`mcg`/`trellis`) with the `tensor_storage` schema at version 0.0.43, which **exactly matches** this ExLlamaV3 fork's installed version.

- Loader consumes it via `config.stc.get_tensor(key + ".trellis")` etc.
  - `exllamav3/modules/linear.py:325-350` (group detection `[["sv","svh"],["su","suh"],"trellis"]`)
  - `exllamav3/modules/quant/exl3.py` (EXL3 module, requires `trellis` int16 3-D)
  - `exllamav3/modules/multilinear.py:32` (`ptrs_trellis` for batched experts)
  - `exllamav3/architecture/glm5_moe_dsa.py:213-218` (detect `.trellis` vs `.weight` → mixed quant works)
- Writer: `exllamav3/conversion/quant_config.py:58`
- The `tensor_storage` block in `quantization_config.json` maps each stored tensor (shape/dtype/bytes).

**Conclusion:** weights load as-is once the architecture module maps names → modules. No new quant code.

---

## 3. Reuse from existing ExLlamaV3 (the GLM-5.2 stack)

The GLM-5.2 bring-up already built most of the surrounding machinery. Reuse targets:

| Mechanism | ExLlamaV3 file | Reuse for V4 |
|---|---|---|
| MLA (latent attn, paged latent cache, b12x kernels) | `exllamav3/modules/attn.py` (2205 L) | MLA query/KV projections, latent cache layout |
| MLA config parsing (`q_lora_rank` etc.) | `exllamav3/architecture/glm5_moe_dsa.py:50` | V4 config reads the same fields |
| **DSA sparse indexer** (`indexer.wq_b`, top-k, gather, IndexCache) | `exllamav3/architecture/glm5_moe_dsa.py:279-317` | **CSA indexer wq_b is the same shape** — `[q_lora_rank → index_head_dim × index_n_heads]`. Direct reuse of the gather/topk/cache plumbing. |
| MoE (routed + shared experts, gate, GEMV) | `exllamav3/modules/block_sparse_mlp.py` (3593 L), `exllamav3/modules/mlp.py` | 256-expert + shared-expert structure |
| MTP / NextN draft | `exllamav3/architecture/glm5_moe_dsa_mtp.py` (325 L) | `num_nextn_predict_layers=1` draft head |
| TransformerBlock / residual | `exllamav3/modules/transformer.py` (684 L) | **extend** for mHC residual |
| EXL3 quant module | `exllamav3/modules/quant/exl3.py` (371 L) | all EXL3 linears |
| TP / segmented / pipeline prefill | `exllamav3/model/model_tp*.py`, GLM F7 pipeline | drop-in once layer math is correct |

---

## 4. The four new mechanisms — reference + port plan

Reference root (abbreviated `$V4`): `/mnt/nvme2n1/gallama2/work/vllm-local-inference-lab/vllm/models/deepseek_v4`
ExLlamaV3 root (abbreviated `$EX`): `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2/exllamav3`

### 4.1 mHC — Manifold-Constrained Hyper-Connections  🟢 DIRECT PORT

Replaces the standard residual add with a learnable mixing across an `hc_mult=4` expanded residual. Present on all 43 layers + the head.

- **Reference (pure Python, 106 lines):** `$V4/../../model_executor/kernels/mhc/torch.py` → `mhc_pre_torch`, `mhc_post_torch`
  - `mhc_pre`: `x @ fn.T` → normalize by rms → split into `pre_mix` (sigmoid+eps), `post_mix` (sigmoid×hc_post_mult), `comb_mix` (`hc_mult×hc_mult` matrix, softmax + Sinkhorn normalize `hc_sinkhorn_iters` times). `layer_input = Σ(pre_mix × residual)`.
  - `mhc_post`: `(mixed_residual = einsum("...ij,...ih->...jh", comb_mix, residual)) + post_mix × x`.
  - `hc_mult3 = hc_mult*2 + hc_mult² = 24` → `fn` has 24 rows; `hc_base` shape `(24,)`, `hc_scale` shape `(3,)`. Matches `hc_{attn,ffn}_{base,fn,scale}` weights exactly.
- **Other reference impls (vLLM fused/fast paths — port later, not for correctness):**
  - `$V4/../../model_executor/kernels/mhc/tilelang.py` (726 L), `tilelang_kernels.py` (811), `triton.py` (220), `aiter.py` (138)
  - `$V4/../../model_executor/layers/mhc.py` (568 L) — the layer wrapper + `mhc_pre_tilelang` / `mhc_fused_post_pre_tilelang` used in the decoder forward.
  - `$V4/nvidia/model.py:1060-1404` — `_run_b12x_mhc_pre`, `_run_b12x_mhc_post_pre`, `hc_pre`, `hc_post_pre`, and the b12x-fused mHC path (`_should_run_b12x_mhc`).
- **ExLlamaV3 target:** new `DSV4/mhc.py` implementing `mhc_pre`/`mhc_post` in plain torch (port of `torch.py`), plus a `DeepseekV4Block` (subclass/variant of `$EX/modules/transformer.py:TransformerBlock`) whose forward is: `mhc_pre(attn) → attn → mhc_post_pre(ffn) → ffn`. See §5.4 for the exact forward shape (from `$V4/nvidia/model.py:1276-1395`).
- **Verdict:** near-direct port. Highest-value copy in the whole project.

### 4.2 Compress RoPE  🟡 ADAPT

Per-layer RoPE: ratio 0 → default RoPE; ratio > 1 → swap base to `compress_rope_theta`, deepseek-yarn scaling, `is_neox_style=False`, mscale disabled. Compressed tokens use divided positions.

- **Reference:**
  - `$V4/common/rope.py` (44 L) — `build_deepseek_v4_rope(config, head_dim, rope_head_dim, max_pos, compress_ratio)`; sets `rope_theta`, `rope_type`, `is_deepseek_v4`, `mscale=0`.
  - `vllm/model_executor/layers/rotary_embedding/deepseek_scaling_rope.py` (344 L) — the deepseek-yarn scaling math + `is_deepseek_v4` branch.
  - Position compression: `vllm/v1/attention/backends/mla/compressor_utils.py:get_compressed_slot_mapping` (referenced from `$V4/sparse_mla.py:23`).
- **ExLlamaV3 target:** extend `$EX/util/rope.py` (`RopeStyle`/`RoPE`) with a deepseek-v4 compress variant; per-layer ratio selects theta + position divisor. Build per-layer cos/sin tables.
- **Verdict:** medium. Recipe is explicit; adapt onto ExLlamaV3's RoPE class.

### 4.3 Grouped MLA output projection (`wo_a.0..7` + `wo_b`)  🟡 ADAPT

The MLA output is projected in **8 groups**: attention output `o (b, h, d)` is reshaped to `(b, n_groups=8, heads_per_group, d)`, each group is down-projected by `wo_a.g` to `o_lora_rank`, then `wo_b` projects the concatenated lora back to `hidden`.

- **Reference:**
  - `$V4/nvidia/ops/o_proj.py` (114 L) — `deep_gemm_fp8_o_proj`: `fused_inv_rope_fp8_quant` (inverse RoPE + FP8 quant) → FP8 einsum `"bhr,hdr->bhd"` with `wo_a` (batched over groups) → `wo_b(z.flatten(1))`. The FP8/`deep_gemm` parts are vLLM-only; the **algebra** is what ports.
  - `$V4/attention.py:256-287` — `self.wo_a = ColumnParallelLinear(...)` with `wo_a.is_bmm = True; wo_a.bmm_batch_size = n_local_groups`; `self.wo_b = RowParallelLinear(...)`.
  - `$V4/attention.py:392-432` — shape assertions: `group_width = heads_per_group * head_dim`; `wo_a`/`wo_b` shape checks.
- **ExLlamaV3 target:** implement `wo_a` as 8 EXL3 `Linear`s (or one batched EXL3 gemm over the group dim) consuming the grouped `o`, then a single EXL3 `Linear` `wo_b`. Reuse `$EX/modules/linear.py` + `$EX/modules/quant/exl3.py`. Inverse-RoPE on the nope slice must happen before `wo_a` (see `fused_inv_rope_fp8_quant`).
- **Verdict:** medium. Structure clear; replace FP8 einsum with EXL3 grouped gemm.

### 4.4 HCA compressor (heavily-compressed attention)  🔴 NEW INFRA

Learned KV compression: on `compress_ratio > 1` layers, `ratio` consecutive tokens' latent KV are merged into **one** compressed KV entry via `compressor.{wkv, wgate, norm, ape}` (RMSNorm + gated projection + absolute-pos embedding). This builds a second, level-compressed KV cache.

- **Reference:**
  - `$V4/compressor.py` (443 L) — `CompressorBackend` + `CompressorMetadata`/`Builder`. KV cache layout: `num_kv_heads=1`, supported head sizes `[512, 1024]`, block size 256.
  - `$V4/common/ops/fused_compress_quant_cache.py` (729 L) — **`compress_norm_rope_store_triton`**: the core kernel (norm → compress-RoPE → quant → store). This is the algorithm to port.
  - `$V4/common/ops/cache_utils.py` (1081 L) — compressed slot mapping, topk alignment (`_SPARSE_PREFILL_TOPK_ALIGNMENT`), the whole compressed-cache layout.
  - `vllm/v1/attention/backends/mla/compressor_utils.py` — `get_compressed_slot_mapping`.
  - `$V4/attention.py:362-374, 595-835` — `self.compressor = DeepseekCompressor(...)` and its forward wiring.
- **ExLlamaV3 target:** a new **compressed KV cache** + slot mapping alongside the existing paged latent cache (`$EX/cache.py` / `$EX/modules/attn.py` cache paths), plus a `DeepseekCompressor` module. The `ape` (absolute pos embed) and `wgate`/`wkv` are small EXL3/fp16 linears.
- **Verdict:** low / largest new chunk. No existing equivalent in GLM or MiniMax work. Reference algorithm is complete; needs new ExLlamaV3 cache infrastructure.

### 4.5 CSA indexer (sparse attention)  🟡 ADAPT — best reuse case

On `compress_ratio == 4` layers: project an indexer query (`indexer.wq_b`), score it against the **compressed** KV, take top-`index_topk=512`, then run sparse attention gathering only those rows. The indexer has its own inner compressor.

- **Reference:**
  - `$V4/attention.py:992-1116` — `DeepseekV4Indexer`: `topk_tokens=index_topk (512)`, `n_head=index_n_heads (64)`, `head_dim=index_head_dim (128)`, `rope_dim=qk_rope_head_dim (64)`; `indexer.wq_b: [q_lora_rank → head_dim*n_head]`; `softmax_scale = head_dim**-0.5`.
  - `$V4/attention.py:950` — `DeepseekV4IndexerCache` (the indexer's own KV cache).
  - `$V4/attention.py:608-722, 662-722` — forward: indexer present → build sparse selection; compressor present → gather.
  - `$V4/sparse_mla.py` (419 L) — `DeepseekV4FlashMLABackend`: sparse-MLA metadata, topk alignment (`_C128A_TOPK_ALIGNMENT=128`), head layout 448 NoPE + 64 RoPE = 512.
  - `$V4/common/ops/fused_indexer_q.py` (450 L) — indexer-Q fused projection.
  - `$V4/nvidia/flashinfer_sparse.py` (902 L), `$V4/nvidia/ops/fused_indexer_q_cutedsl.py` (610 L), `$V4/nvidia/ops/sparse_attn_compress_cutedsl.py` (2164 L) — vendor fast paths (port later).
- **ExLlamaV3 target:** **reuse the GLM-5.2 DSA gather/topk/paged-latent-cache stack** from `$EX/modules/attn.py` + `$EX/architecture/glm5_moe_dsa.py:279-317`. The GLM indexer `wq_b` is already `[q_lora_rank → index_n_heads × index_head_dim]` — identical shape to V4. Port only: V4's `weights_proj`, the inner compressor, and selection against the **compressed** (not full) KV.
- **Verdict:** medium. Gather/topk already exist for GLM; port the indexer scoring + compressed-KV selection.

### 4.6 MoE routing extras (`sqrtsoftplus`, `tid2eid`, `swiglu_limit`)  🟢 DIRECT PORT

- **Reference:**
  - `$V4/nvidia/model.py:149-202` — `DeepseekV4MLP`: `swiglu_limit` → `SiluAndMulWithClamp(swiglu_limit)`.
  - `$V4/nvidia/model.py:579-800` — `DeepseekV4MoE`: `scoring_func = sqrtsoftplus`; `tid2eid` (deterministic token-id→expert table) set for `layer_index < num_hash_layers (3)`; MegaMoE vs fused-MoE paths.
  - `sqrtsoftplus` math: `vllm/model_executor/layers/fused_moe/router/fused_topk_bias_router.py:224,266` + `vllm/model_executor/layers/fused_moe/config.py:140`.
- **ExLlamaV3 target:** add `SiluAndMulWithClamp` activation; add `sqrtsoftplus` to the MoE router in `$EX/modules/block_sparse_mlp.py`; add a `tid2eid` lookup path for the first 3 layers.
- **Verdict:** high / well-contained.

---

## 5. Implementation phases (each phase = verifiable milestone)

Per repo fast-iterate rule: one run, compare against the previous best; sparse/high-context first once sparse exists; always gate on coherent generation, not just speed.

### Phase 0 — scaffolding + load
- `mv` the trailing-space dir name off.
- Create `$EX/architecture/deepseek_v4.py` with `DeepseekV4Config(arch_string="DeepseekV4ForCausalLM")` parsing all §1.1 fields via `read_cfg`; register in `$EX/architecture/architectures.py`.
- Create `DSV4/` experiment log.
- **Verify:** model config loads; weights map to (not-yet-implemented) modules without name errors; `--print-config`-style audit prints the resolved layer→ratio map.

### Phase 1 — dense correctness (ratio-0 layers + MLA + mHC + MoE)
- Port mHC (`DSV4/mhc.py`, from `$V4/.../kernels/mhc/torch.py`).
- Implement MLA forward (`wq_a`→`q_norm`→`wq_b`; `wkv`→`kv_norm`; RoPE on the 64-dim slice; attention; grouped `wo_a`/`wo_b` with inverse-RoPE before `wo_a`).
- Build `DeepseekV4Block` forward: `mhc_pre(attn) → attn → mhc_post_pre(ffn) → ffn` (from `$V4/nvidia/model.py:1276-1395`).
- MoE: `sqrtsoftplus` + `tid2eid` (3 layers) + `swiglu_limit` clamp + shared expert.
- Compress-RoPE stubbed to default for ratio-0 layers.
- **Verify:** short-context (≤8k) greedy generation on layers 0,1,42 path matches vLLM reference logits/coherent generation. This is the bulk of correctness and unblocks everything.

### Phase 2 — HCA compressor (ratio-128 layers)
- Build the compressed KV cache + `get_compressed_slot_mapping` (port from `cache_utils.py` / `compressor_utils.py`).
- Port `compress_norm_rope_store` (norm+rope+store) → `DeepseekCompressor` module using `compressor.{wkv,wgate,norm,ape}`.
- Compress-RoPE (ratio>1): `compress_rope_theta`, deepseek-yarn, divided positions.
- **Verify:** mid-context generation with ratio-128 layers coherent vs reference.

### Phase 3 — CSA indexer (ratio-4 layers, sparse)
- Reuse GLM-5.2 DSA gather/topk/paged-latent-cache from `$EX/modules/attn.py`.
- Port V4 indexer scoring (`indexer.wq_b`, `weights_proj`, inner `indexer.compressor`) selecting top-512 against the **compressed** KV.
- **Verify:** long-context (32k+) sparse generation coherent; prefill+decode throughput logged (both columns, per repo rule).

### Phase 4 — NextN/MTP + placement/speed
- Wire `num_nextn_predict_layers=1` draft head (reuse `$EX/architecture/glm5_moe_dsa_mtp.py` infra + `$V4/nvidia/mtp.py`).
- Pin exact-placement YAML (per repo "pin placement for reference" rule); TP over the two RTX PRO 6000 Blackwell (192 GB holds 136 GB + cache).
- Promote fastest correctness-validated profile through a launcher.

---

## 6. File reference index

### vLLM fork — `/mnt/nvme2n1/gallama2/work/vllm-local-inference-lab`
Model module root: `vllm/models/deepseek_v4/`

| Component | Path | L |
|---|---|---|
| Model assembly (MLP, MoE, DecoderLayer) | `vllm/models/deepseek_v4/nvidia/model.py` | 1953 |
| Attention (MLA + grouped o + compressor/indexer wiring) | `vllm/models/deepseek_v4/attention.py` | 1137 |
| HCA compressor backend | `vllm/models/deepseek_v4/compressor.py` | 443 |
| CSA sparse-MLA backend | `vllm/models/deepseek_v4/sparse_mla.py` | 419 |
| b12x MLA kernel | `vllm/models/deepseek_v4/nvidia/b12x.py` | 846 |
| MTP draft head | `vllm/models/deepseek_v4/nvidia/mtp.py` | 544 |
| DSpark draft model | `vllm/models/deepseek_v4/nvidia/dspark.py` | 560 |
| **mHC pure-torch reference** | `vllm/model_executor/kernels/mhc/torch.py` | **106** |
| mHC layer + tilelang/triton/aiter kernels | `vllm/model_executor/layers/mhc.py`, `vllm/model_executor/kernels/mhc/{tilelang,tilelang_kernels,triton,aiter}.py` | 568/726/811/220/138 |
| Grouped o-proj (FP8 einsum) | `vllm/models/deepseek_v4/nvidia/ops/o_proj.py` | 114 |
| Compress-RoPE builder | `vllm/models/deepseek_v4/common/rope.py` | 44 |
| deepseek-yarn RoPE | `vllm/model_executor/layers/rotary_embedding/deepseek_scaling_rope.py` | 344 |
| Compress-store kernel | `vllm/models/deepseek_v4/common/ops/fused_compress_quant_cache.py` | 729 |
| Indexer-Q fused projection | `vllm/models/deepseek_v4/common/ops/fused_indexer_q.py` | 450 |
| Compressed cache utils / slot mapping | `vllm/models/deepseek_v4/common/ops/cache_utils.py` | 1081 |
| Fused QK rmsnorm | `vllm/models/deepseek_v4/common/ops/fused_qk_rmsnorm.py` | 96 |
| Compressed slot mapping (generic) | `vllm/v1/attention/backends/mla/compressor_utils.py` | — |
| sqrtsoftplus router | `vllm/model_executor/layers/fused_moe/router/fused_topk_bias_router.py:224,266` | — |
| Config (transformers) | `vllm/transformers_utils/configs/deepseek_v4.py` | 23 |
| Registry mapping | `vllm/model_executor/models/registry.py:94,590,613` | — |
| Serving script (reference flags) | `serve-ds4-flash.sh` | — |

### ExLlamaV3 — `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2`
| Component | Path | L |
|---|---|---|
| Architecture registry (add `DeepseekV4ForCausalLM` here) | `exllamav3/architecture/architectures.py` | 121 |
| GLM-5.2 MLA+indexer config (reuse pattern) | `exllamav3/architecture/glm5_moe_dsa.py` | 336 |
| GLM indexer wq_b wiring (reuse for CSA) | `exllamav3/architecture/glm5_moe_dsa.py:279-317` | — |
| MLA attention / b12x / gather / latent cache | `exllamav3/modules/attn.py` | 2205 |
| MoE (routed+shared, GEMV) | `exllamav3/modules/block_sparse_mlp.py` | 3593 |
| TransformerBlock (extend for mHC) | `exllamav3/modules/transformer.py` | 684 |
| Linear / EXL3 group loading | `exllamav3/modules/linear.py:325-350` | — |
| EXL3 quant module | `exllamav3/modules/quant/exl3.py` | 371 |
| RoPE (add compress variant) | `exllamav3/util/rope.py` | — |
| MTP draft infra (reuse) | `exllamav3/architecture/glm5_moe_dsa_mtp.py` | 325 |
| Config base / arch resolution | `exllamav3/model/config.py:34,186-199` | — |

---

## 7. Risks & open questions

1. **HCA compressed cache** is the only piece with no ExLlamaV3 precedent. Budget the most time here; it may need changes to `$EX/cache.py` and the cache-balanced placement YAMLs.
2. **EXL3 vs FP8**: every vLLM fused op is FP8/`deep_gemm`. Ports must target EXL3 `Linear` + ExLlamaV3 kernels. Correctness first (plain-torch paths from the `torch.py` references), speed later.
3. **Determinism**: V4 prefill MoE likely has the same atomic-scatter nondeterminism as GLM-5.2 (see root `AGENTS.md`). Gate V4 correctness on coherent generation + top-k overlap, **not** exact first-token equality.
4. **`tid2eid` deterministic routing** on the first 3 layers needs `input_ids` threaded into the MoE forward — confirm ExLlamaV3's MoE forward signature exposes token ids (GLM's does via `dflash_target_uses_tp_dispatch`-style plumbing; verify).
5. **Reference ground truth**: the local vLLM fork is the porting source. The model dir's `DeepSeek_V4.pdf` + HF `inference/`/`encoding/` are the authoritative spec for anything ambiguous.
6. **Naming**: fix the trailing-space directory name before any path-dependent work.

---

## Next action

Start **Phase 0 + Phase 1**: scaffold `$EX/architecture/deepseek_v4.py` + `DSV4/mhc.py`, register the arch, and get a dense (ratio-0 layer) forward running and matching the vLLM reference at short context.
