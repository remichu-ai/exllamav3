# GLM-5.2 MTP Layer — Standalone Quant + Patch-In Guide

> **Status:** Architecture wired + quantized (2026-07-03); runtime pending F1 completion.
> The MTP (NextN) layer was **NOT** included in the finished full-model body quant;
> it has now been quantized standalone at 4.0 bpw and staged for patch-in.
>
> **Bitrate decision: 4.0 bpw** (see §2.1 below for the sizing analysis that
> drove this choice). The converter `--mtp_bits` default is already 4.
>
> **Quant artifact:** `GLM/mtp_out/model.layers.78.safetensors` (4.650 GiB, 4.014 bpw,
> 3131 tensors, all 791 source tensors verified present).
>
> **Audience:** a fresh pi session pointed here after the body quant completes.

---

## 0. Weight sizing (measured 2026-07-03 from BF16 source)

Dumped from the actual `model.layers.78.*` safetensors headers in
`/home/remichu/gallama/models/GLM-5.2-Full`.

### Total stored size (all 256 experts on disk)

| component | params | BF16 source |
|---|---:|---:|
| **mlp experts (256 routed)** | 9.66 B | **18.000 GiB** |
| self_attn (incl DSA indexer) | 174 M | 0.325 GiB |
| eh_proj (2H→H fusion) | 75 M | 0.141 GiB |
| mlp shared experts | 38 M | 0.070 GiB |
| router gate + e_score_bias + norms | ~1.6 M | 0.003 GiB |
| **TOTAL** | **9.953 B** | **18.539 GiB** |

**Projected size at candidate bpw (linears quantized, norms/gates BF16):**

| bpw | total size |
|---:|---:|
| 2.25 | 2.61 GiB |
| 3.0 | 3.48 GiB |
| **4.0** | **4.64 GiB** ← chosen |
| 6.0 | 6.95 GiB |
| 8.0 | 9.27 GiB |

### Active per-token read (what runs at decode — only 8+1 experts active)

Only ~0.59 B params are active per draft token, so the draft step is cheap
relative to the main model regardless of bpw:

| bpw | per-token read | % of main-model's 12.6 GB/token |
|---:|---:|---:|
| 2.25 | 158 MiB | 1.2% |
| **4.0** | **281 MiB** | **2.2%** |
| 6.0 | 422 MiB | 3.4% |
| 8.0 | 562 MiB | 4.4% |

The active breakdown (8 routed experts 302 M + shared 38 M + attn/indexer 174 M
+ eh_proj 75 M ≈ 589 M) means even at 8 bpw the draft step adds only ~4.4% to
the main model's per-token weight read — so the bpw choice is dominated by
**on-disk/on-VRAM footprint** and **acceptance-rate preservation**, not by
draft-step latency.

---

## 1. Why the body quant does not include MTP

The GLM-5.2 source checkpoint packs the MTP/NextN layer as **`model.layers.78`**
(one past the 78 regular blocks, indices 0–77). Its config:

```json
"num_hidden_layers": 78,
"num_nextn_predict_layers": 1
```

Layer 78 carries tensors unique to it (the actual MTP machinery):

- `model.layers.78.eh_proj.weight`           — embedding-head projection (input fusion)
- `model.layers.78.enorm.weight`             — embedding RMSNorm
- `model.layers.78.hnorm.weight`             — hidden RMSNorm
- `model.layers.78.shared_head.norm.weight`  — shared head norm
- plus a regular `self_attn.*` (MLA) + `mlp.*` (MoE) + `input_layernorm` + `post_attention_layernorm`

The GLM architecture file (`exllamav3/architecture/glm5_moe_dsa.py`) only builds
`range(config.num_hidden_layers)` = **layers 0–77**:

```python
self.modules += [ TransformerBlock(...) for idx in range(config.num_hidden_layers) ]  # 0..77
```

Its docstring says so explicitly: *"DSA indexer / MTP fields are present in
config.json but unused here."* There is **no `mtp` entry in
`config.model_classes`** (only `{"text": GlmMoeDsaModel}`), so `mtp_model` is
`None` end-to-end in `convert_model.main`. As a result:

- Layer 78 is never constructed as a module.
- Its tensors are never read, never quantized, never written to the output.
- The converter raises **no error** — unclaimed tensors are silently omitted.
- `compile.py` only emits tensors from `model.modules` + `mtp_model.modules`
  (None) + `get_additional_compiled_tensors`.

So the body quant output is **78 blocks + embed + final norm + lm_head only**.
The indexer rerun (DSA "lighting indexer") is orthogonal — it adds the indexer
submodule onto "full" indexer layers *within* 0–77; it does not touch layer 78.

## 2. Good news: MTP can be quantized separately and patched in

The MTP quant path in the converter is **fully decoupled** from the body.
See `convert_model.py` around line 789:

```python
# Quantize additional modules
if mtp_model:
    for idx, module in enumerate(mtp_model.modules):
        ...
        quantize_linears_single(args, linears, config, strategy, idx,
                                devices, device_ratios, None, None)
        #                                capture_H=None ^  ^ state=None
```

`capture_H=None, state=None` means the MTP linears are quantized with
**no calibration state and no Hessian capture**. In
`modules/quant/exl3_lib/quantize.py:finalize_capture_H`, a meta/zero Hessian
triggers the **uncalibrated fallback** (RTN, `q_fallback = True`):

```python
if H_data["H"].is_meta:
    H_data["L"] = None
    H_data["q_fallback"] = True
    ...
```

So:

| Question | Answer |
|---|---|
| Does MTP quant need the body's calibration state? | **No** (hardcoded `None`). |
| Does it need to forward calibration through the 78 body layers? | **No** (no forward at all for MTP). |
| Can it run as a standalone job? | **Yes.** Completely decoupled. |
| Can the output be patched into the existing quant dir? | **Yes.** Re-run `compile_model` or append a shard + patch the index. |
| Does patching touch the body qtensors? | **No.** Body is untouched. |

### Calibrated vs Uncalibrated — decision

- **Uncalibrated (RTN):** round weights to nearest value, no activation info.
  This is what the MTP path does, and what Qwen3.5's MTP head does by convention.
- **Calibrated (GPTQ):** capture real input activations, optimize rounding to
  minimize output error. The body (2.25 bpw) gets this; it matters a lot at low bpw.

**At 8.0 bpw the GPTQ advantage is marginal** (RTN is already near-lossless).
For a *draft head* (speculative decoding — main model always verifies), the
difference is in the noise.

### 2.1 Bitrate decision: **4.0 bpw** (chosen 2026-07-03)

The doc's original recommendation was 8.0 bpw (max safety for the draft head).
After measuring the actual layer-78 weight sizes (§0), the decision was revised
to **4.0 bpw** for these reasons:

1. **It's a draft head — the main model always verifies.** Quant error in the
   draft only costs acceptance rate, never output correctness. A rejected draft
   simply falls back to the verifier's token. So we can spend precision more
   aggressively than on the body.
2. **VRAM footprint matters.** At 4.0 bpw the MTP layer is **4.64 GiB** vs
   9.27 GiB at 8.0 bpw — half the VRAM on a rig where the 24 GB cards (4090/
   3090) are already tight. The single MTP block can sit comfortably on a 6000
   Pro at 4.64 GiB; at 9.27 GiB it competes with body-layer caches.
3. **Draft-step latency is not the constraint.** Even at 8 bpw the per-token
   active read is only 4.4% of the main model (281 MiB at 4 bpw = 2.2%). The
   MTP forward is bandwidth-bound on the same ~0.59 B active params regardless;
   4 vs 8 bpw halves the read but it was already negligible, so the bpw choice
   does not change draft latency meaningfully.
4. **4 bpw is a well-tested EXL3 operating point** (the body runs at 2.25 bpw;
   the indexer at 6; 4 is a safe middle for a 256-expert MoE block). The
   converter `--mtp_bits` default is already 4.
5. **Acceptance-rate risk at 4 bpw is acceptable.** Self-speculation lives or
   dies on acceptance rate (60–80% expected). 4 bpw RTN on a draft head is
   coarse but the draft only needs to be *directionally* right (top-1 match
   with the verifier) most of the time. If measured acceptance is too low, the
   cheapest fix is re-running the standalone MTP quant at 6.0 bpw (4.64→6.95
   GiB) — no body re-quant needed.

**If 4 bpw proves too lossy in practice** (acceptance < ~50%), bump to **6.0 bpw**
(6.95 GiB, still fits a 6000 Pro). 8.0 bpw remains the safe fallback if VRAM
allows.

> If you ever want calibrated MTP later, the converter must be extended to
> forward calibration through the body and feed it as MTP input state. That is a
> code change and still requires **no body re-quant** (forward-only). Out of
> scope here.

---

## 3. Architecture wiring (DONE 2026-07-03)

The converter already supports MTP models generically — it just had no GLM MTP
class. This is now implemented, mirroring the existing `qwen3_5_mtp.py` pattern.

### 3.1. Reference files to read first

- `exllamav3/architecture/qwen3_5_mtp.py` — the template. Shows the `Model`
  subclass, module list, `qbits_key = "mtp_bits"`, and the `--mtp_bits` plumbing.
- `exllamav3/architecture/qwen3_5.py` lines ~124–144 — how an arch registers an
  MTP model class:
  ```python
  self.mtp_num_hidden_layers = self.read_cfg(int, pfx("mtp_num_hidden_layers"), 0)
  if self.mtp_num_hidden_layers == 0:
      del self.model_classes["mtp"]
  ```
- `exllamav3/architecture/glm5_moe_dsa.py` — the GLM body arch (MLA module,
  BlockSparseMLP, RMSNorm, the indexer registration). The MTP layer reuses these
  exact modules; only the input-fusion pieces (`eh_proj`/`enorm`/`hnorm`) are new.
- `convert_model.py:789-860` — the generic MTP quant loop (already correct).
- `compile.py` — already merges `mtp_model.modules` into shards; no change needed
  there.

### 3.2. Inspect the actual layer-78 tensors first

Before writing code, dump the exact keys/shapes so the module constructors match:

```bash
/home/remichu/miniconda3/envs/exl_glm/bin/python - <<'PY'
import json
idx = json.load(open("/home/remichu/gallama/models/GLM-5.2-Full/model.safetensors.index.json"))
ks = [k for k in idx["weight_map"] if k.startswith("model.layers.78.")]
for k in sorted(ks):
    print(k)
PY
```

Expected (from the index): `eh_proj`, `enorm`, `hnorm`, `shared_head.norm`,
`input_layernorm`, `post_attention_layernorm`, full `self_attn.*` (incl.
`indexer.*` — layer 78 is an indexer "full" layer), full `mlp.*` (256 experts +
shared + gate). Confirm shapes against the HF reference model
(`/home/remichu/gallama/models/GLM-5.2-Full`) and the vLLM/llama.cpp GLM-DSA
reference code (`vllm` `glm4_moe_lite.py`, `llama.cpp` `src/models/glm-dsa.cpp`).

### 3.3. ✅ Created: `exllamav3/architecture/glm5_moe_dsa_mtp.py`

`GlmMoeDsaMTPModel(Model)` builds layer 78 (verified against the BF16 source):

1. **Input fusion** — `GlmMoeDsaMTPInputLayer`
   (`exllamav3/modules/arch_specific/glm5_moe_dsa_mtp.py`): faithful to the vLLM
   reference (`glm4_moe_lite_mtp.py` `Glm4MoeLiteMultiTokenPredictorLayer.forward`):
   `hidden = hnorm(prev_hidden); emb = enorm(token_embed); x = eh_proj(cat([emb, hidden]))`.
   The cat order is **[embed, hidden]** (matches vLLM line 130-131). The embedding
   is borrowed from the target model in `attach_to()`.
2. **One `TransformerBlock`** reusing `MLA` + `BlockSparseMLP` exactly as the body
   (constructors copied from `glm5_moe_dsa.py`), with `key = "model.layers.78"`,
   `qmap = "block.attn"` / `"block.mlp"`, and `qbits_key = "mtp_bits"` on all
   linears (MLA module now accepts an optional `qbits_key` param, defaulting to
   `"bits"` so the body is unaffected).
3. **Indexer registered** on layer 78 by tensor-presence detection (the body's
   `indexer_types` list has only 78 entries, 0–77, so there is no entry for layer
   78 — detect via `has_tensor(...indexer.wq_b...)` instead). Indexer linears are
   overridden to `qbits_key = "mtp_bits"` after registration.
4. **`shared_head.norm`** — final RMSNorm (`model.layers.78.shared_head.norm`).
   The logits head is **tied** to the main `lm_head` (the checkpoint has only
   `shared_head.norm.weight`, no separate `shared_head.head` tensor;
   `tie_word_embeddings = False`). `attach_to()` borrows the target's `lm_head`
   for draft logits via `sample_from_state`.

**Design notes for the runtime (F5 step 2, post-F1):**
- `attach_to(target)` borrows the target's embedding + lm_head, and tells the
  target to export its final-norm hidden state via
  `draft_verifier_params["export_state_norm_keys"]`.
- `default_draft_size = 1` (depth-1 draft — one token — to start).
- The self-speculative accept/reject loop touches the same generator/scheduling
  code that F1 (per-segment CUDA graphs) is modifying, so runtime MTP work is
  deferred until F1 lands.

### 3.4. Wire it into the GLM config

In `exllamav3/architecture/glm5_moe_dsa.py`, `GlmMoeDsaConfig.__init__`:

```python
super().__init__(
    directory,
    {"text": GlmMoeDsaModel, "mtp": GlmMoeDsaMTPModel},   # add mtp
    **kwargs,
)

# ... existing fields ...

self.num_nextn_predict_layers = self.read_cfg(int, "num_nextn_predict_layers", 0)
if self.num_nextn_predict_layers == 0:
    del self.model_classes["mtp"]
```

`Config.from_config(config, component = "mtp")` (called in `get_base_model`) will
then instantiate it automatically once it's in `model_classes`.

### 3.5. Confirm `--mtp_bits` plumbing already exists

`convert_model.py:575` already passes `args["mtp_bits"]` into `create_q_strategy`.
Check `convert.py` argument parsing has `--mtp_bits` (it does for Qwen3.5; if the
GLM script omits it, pass `--mtp_bits 8.0`). The qmap/strategy layer assigns MTP
linears the `mtp_bits` bitrate via their `qbits_key`.

---

## 4. Quantize the MTP layer only (after body quant is done)

This is a **fast, standalone** job — one layer, uncalibrated. It does **not**
touch the body qtensors.

### 4.1. Environment (per repo AGENTS.md)

- Env: **`exl_glm`** (CUDA 13.2 / torch 2.12). Not `exl_minimax`.
- Python: `/home/remichu/miniconda3/envs/exl_glm/bin/python`
- Worktree: `/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2` (branch `glm5.2-phase1`)
- Required: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- `GLM_MLA_ABSORBED=0`, `GLM_DSA_SPARSE=1` (same as the body quant — see
  `GLM/quantize_glm5_2_full_2.25bpw_2xrtx6000.sh` for the rationale).

### 4.2. Paths

```
IN_DIR   = /home/remichu/gallama/models/GLM-5.2-Full          # BF16 source (layer 78 lives here)
BODY_DIR = /mnt/ubuntu-extra/gallama3/models/GLM-5.2-exl3-2.25bpw-idx6.0   # finished body quant
WORK_DIR = a fresh empty dir on nvme2n1 (MTP qtensors are tiny: ~one layer)
OUT_DIR  = MTP-only staging dir (do NOT overwrite BODY_DIR yet)
```

> Use separate `WORK_DIR` / `OUT_DIR` from the body so the body is never at risk.
> MTP at 8 bpw ≈ a few GB; disk is a non-issue here.

### 4.3. Run

The generic converter supports quanting a model that has only an `mtp` component
*if* the arch lets you select it. The clean approach is to run the **full**
converter (it will skip already-irrelevant body work) but with `--mtp_bits 8.0`.
However, since the body is already quantized, the simplest safe path is:

**Option A — quant MTP into its own qtensors dir, then merge at compile.** Write
a small driver script (or a one-off `convert.py` invocation) that:
1. Builds `config` + `model` + `mtp_model` from `IN_DIR` (source).
2. Runs only the `if mtp_model:` block of `convert_model.main` (lines 789–855),
   writing `qtensors/model.layers.78.*.safetensors` to `WORK_DIR`.
3. Stops before body compile.

Because the MTP path needs no calibration and no body forward, you can also just
let the full converter run with a tiny calibration set — it will do the body
*anyway* (wasteful). **Prefer Option B.**

**Option B (recommended) — minimal converter flag.** Add a `--mtp_only` switch
to `convert.py`/`convert_model.py` that, when set:
- still builds `config` + `model` (needed to define `model_classes` + dims), but
- skips the body module loop entirely (`for idx, module in enumerate(model.modules)`),
- runs only the `if mtp_model:` block,
- compiles into `OUT_DIR` (MTP tensors only).

This is a ~5-line guard around the body loop. Output = a staging dir with just
`model.layers.78.*` tensors + a partial `model.safetensors.index.json`.

> The MTP linears are quantized uncalibrated regardless (the converter hardcodes
> `capture_H=None`), so `--mtp_only` needs no calibration rows/cols. The
> `--mtp_bits 8.0` arg sets the bitrate.

---

## 5. Patch the MTP layer into the body quant

After step 4, you have the body at `BODY_DIR` and MTP tensors in `OUT_DIR`
(staging). Merge them:

### 5.1. Re-compile the full model (cleanest)

The most robust merge is to re-run `compile_model` with **both** the body
`qtensors/` and the new MTP `qtensors/` visible. Two ways:

**(a) If you kept the body `WORK_DIR/qtensors/`:** copy the MTP
`qtensors/model.layers.78.*.safetensors` into the body work dir's `qtensors/`,
then re-run `compile_model` against that combined `qtensors/` dir, writing to a
**new** `OUT_DIR_FULL`. It re-shards everything (body + MTP) into clean shards.
This is the safest, produces a self-consistent `model.safetensors.index.json`
and `config.json`.

**(b) If the body `WORK_DIR` was cleaned up:** append-only patch — write the MTP
tensors as one extra shard (`model-{N+1}-of-{N+1}.safetensors`) in a copy of
`BODY_DIR`, and manually:
- add each `model.layers.78.*` key → that shard filename in
  `model.safetensors.index.json` `weight_map`,
- update `metadata.total_size`,
- update the shard `of-` count in **all** shard filenames (rename) — fiddly, so
  prefer (a).

### 5.2. config.json

The body `config.json` already has `num_nextn_predict_layers: 1` (copied from
source), so no config change is needed for the tensor set. After merge, verify
the output `config.json` still carries `num_nextn_predict_layers: 1` and the
full `indexer_types` list (78 entries).

### 5.3. Verify the patched model

Sanity checks before declaring done:

1. **Tensor completeness** — every layer-78 source key is present in the merged
   output index:
   ```bash
   /home/remichu/miniconda3/envs/exl_glm/bin/python - <<'PY'
   import json
   src = json.load(open("/home/remichu/gallama/models/GLM-5.2-Full/model.safetensors.index.json"))
   out = json.load(open("BODY_DIR/model.safetensors.index.json"))  # point at merged
   miss = [k for k in src["weight_map"] if k.startswith("model.layers.78.") and k not in out["weight_map"]]
   print("missing layer-78 tensors:", miss)
   assert not miss
   PY
   ```
2. **No body regression** — confirm a few body layer keys (e.g.
   `model.layers.0.self_attn.q_a_proj.weight`,
   `model.layers.77.mlp.gate.weight`) are byte-identical to the pre-patch body
   (same shard bytes or same hash). The patch must not have rewritten body
   shards unless you re-compiled (5.1a), in which case re-confirm a generated
   greedy decode still matches the body-only quant on a fixed prompt.
3. **Load test** — load the merged model in EXL3 and run a short forward; ensure
   no `KeyError`/missing-tensor on layer 78. (Full MTP *forward* support in the
   runtime is a separate task from quanting — this doc only covers getting the
   weights into the artifact. Loading without invoking MTP should still work;
   invoking MTP needs runtime/generator changes not covered here.)

---

## 6. Rollback

If the patch is bad, the body quant at `BODY_DIR` is untouched (you wrote to a
new dir in 5.1a or kept a copy). Delete the merged dir and redo from the body.

---

## 7. Summary / TL;DR for the next session

1. The body quant (layers 0–77 + embed + norm + lm_head + indexer) does **not**
   include the MTP layer (`model.layers.78`). This is by construction, not a bug.
2. MTP can be quantized **separately, uncalibrated, at 4.0 bpw** — fast, no body
   re-quant, no calibration forward through the body. (Bump to 6.0 bpw if
   acceptance is too low; see §2.1.)
3. ✅ **Architecture is wired** (2026-07-03): `exllamav3/architecture/glm5_moe_dsa_mtp.py`
   (`GlmMoeDsaMTPModel`) + `exllamav3/modules/arch_specific/glm5_moe_dsa_mtp.py`
   (`GlmMoeDsaMTPInputLayer`) are created and registered as `model_classes["mtp"]`
   in `GlmMoeDsaConfig`, gated on `num_nextn_predict_layers`. Verified:
   `Model.from_config(config, component="mtp")` constructs against the BF16 source,
   all 791 layer-78 tensors resolve, all 780 linears assign to `mtp_bits` = 4 bpw
   via `create_q_strategy`. Body model loading is unaffected (the MLA module now
   accepts an optional `qbits_key` param, defaulting to `"bits"`).
4. ✅ **Quantized** (2026-07-03): `GLM/quantize_mtp_parallel.py` (parallel mode,
   2× RTX 6000) produced `GLM/mtp_out/model.layers.78.safetensors` — 3131 tensors,
   4.650 GiB, **4.014 bpw**. All 791 source tensors verified present (780 quantized
   linears with complete EXL3 parts + 11 passthrough). 15.7 min wall time.
5. **Patch-in** (next): merge the staging file into the body quant dir per §5
   (append a shard + patch `model.safetensors.index.json`, or re-compile).
6. **Runtime** (post-F1): implement the depth-1 self-speculative draft loop in
   the generator. Deferred until F1 (decode graphs) lands — both touch the same
   scheduling code.

### Key files

- Body arch: `exllamav3/architecture/glm5_moe_dsa.py`
- MTP template: `exllamav3/architecture/qwen3_5_mtp.py`
- MTP input-layer module template: `exllamav3/modules/arch_specific/qwen3_5_mtp.py`
- Converter MTP loop: `exllamav3/conversion/convert_model.py:789-855`
- Compile/merge: `exllamav3/conversion/compile.py`
- Body quant script (env/flags reference): `GLM/quantize_glm5_2_full_2.25bpw_2xrtx6000.sh`
- HF reference model: `/home/remichu/gallama/models/GLM-5.2-Full`
- HF reference forward: vLLM `glm4_moe_lite.py`, llama.cpp `src/models/glm-dsa.cpp`

### Env recap

```
env: exl_glm  (/home/remichu/miniconda3/envs/exl_glm/bin/python, CUDA 13.2/torch 2.12)
worktree: /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2  (branch glm5.2-phase1)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GLM_MLA_ABSORBED=0
GLM_DSA_SPARSE=1
MTP bitrate: 4.0 bpw (uncalibrated/RTN; bump to 6.0 if acceptance too low)
```
