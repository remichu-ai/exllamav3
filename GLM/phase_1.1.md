# Phase 1.1 — Validate the Quantized GLM-5.2 Minimodel (Generation Correctness)

**Status:** DONE (2026-06-23). See `GLM/experiment_result.md` (Phase 1.1 entry).
Tasks 1 (unquantized) and 2 (quantized) both PASS; the HF reference probe (Task 3)
matches EXL3 token-for-token for the first 6 greedy tokens. This doc is kept for
reference. Phase 1 *code* was done, committed, and the EXL3 quant finished
separately; this document is what a **fresh session** did next, once the quant of
the minimodel had finished.

Companion docs (read for full background): `GLM/FINDINGS.md`, `GLM/PLAN.md`,
`GLM/phase_1_minimodel_quant.md`, `GLM/experiment_result.md` (already updated with the
Phase-1 code-validation results).

---

## ⚠️ Read this first — where the code lives

The GLM-5.2 code is **only** in the worktree, on a feature branch. It is **not** on
`master` (master is the active MiniMax-M3 work and must not be touched).

```
worktree : /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
branch   : glm5.2-phase1
```

A fresh session's CWD will most likely be the main repo
`/mnt/nvme2n1/gallama2/minimaxm3/exllamav3` (master). **You must operate from the
worktree**, otherwise the installed/main `exllamav3` (which has no GLM arch) is used and
every import/Config load will fail. Two equivalent options:

```bash
cd /mnt/nvme2n1/gallama2/work/exllamav3-glm5.2        # option A: just cd there
# or, from anywhere:
export PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2   # option B
```

Verify the GLM arch is registered from your shell before doing anything:
```bash
PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2 \
/home/remichu/miniconda3/envs/exl_minimax/bin/python -c \
"from exllamav3.architecture.architectures import get_architectures as g; print('GlmMoeDsaForCausalLM' in g())"
# must print True
```

---

## What Phase 1 already proved (so you don't redo it)

All of the following already passed (see `GLM/experiment_result.md`, 2026-06-23 entry):

- `Config.from_directory` loads the full + minimodel as `GlmMoeDsaForCausalLM`.
- MLA module (`exllamav3/modules/mla.py`) matches an independent pure-PyTorch reference
  on **real layer-0 weights** to **max abs diff 1.3e-5** (essentially exact).
- End-to-end **no-cache** forward (`flash_attn_nc`) through all 4 minimodel layers
  (MLA + dense MLP + MoE routing): 0 NaN/Inf, 61/64 unique greedy tokens.
- All quant prerequisites (Config + Model + Tokenizer + calibration data) verified.

**Critical distinction:** the quant calibration runs **only** `flash_attn_nc` (no KV
cache) — see `exllamav3/conversion/convert_model.py` (params use `attn_mode:
"flash_attn_nc"`). So the quant completing does **not** prove generation works.
Generation uses the **cache path** (`flash_attn`), which is **still untested**.

---

## The one real risk to watch

`exllamav3/modules/mla.py` `MLA` reports `num_kv_heads = 64`, `head_dim = 256` and
asserts `v_head_dim == qk_head_dim == 256` so K and V share one cache width. The cache
allocator (`exllamav3/cache/fp16.py`) sizes each layer as
`(pages, page, num_kv_heads, head_dim)`. If any of that is wrong, generation (the cache
path) breaks even though the no-cache forward is perfect. The first generation run is
the real proof of the cache plumbing.

---

## Model paths

| What | Path |
|------|------|
| Full BF16 model | `/home/remichu/gallama/models/GLM-5.2-Full` |
| Unquantized 4-layer minimodel | `/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer` |
| **EXL3 3bpw minimodel (quant output)** | `/mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3bpw-mini-4layer` |

Confirm the quant actually produced output before starting:
```bash
ls -la /mnt/nvme2n1/gallama2/models/GLM-5.2-exl3-3bpw-mini-4layer
# expect config.json + output.safetensors (+ index) + tokenizer.json
```

---

## Required run settings (per repo AGENTS.md + the testing skill)

Always:
```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=4          # RTX PRO 6000 Blackwell, 96 GB
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/mnt/nvme2n1/gallama2/work/exllamav3-glm5.2
```
Verify the log/name shows `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`; do not
trust the ordinal.

---

## Tasks

### Task 1 — Validate the KV-cache generation path on the UNQUANTIZED minimodel

**Why first:** it exercises the untested `flash_attn` cache path of the MLA module,
independent of whether the quant is good. It's unblocked right now (minimodel ~24 GB,
fits one GPU) and the script is reused verbatim for the quantized model in Task 2.

**Deliverable:** `GLM/test_minimodel_generate.py`. API that's already wired up:

- `model_init.init(args)` returns `(Model, Config, Cache, Tokenizer)`. Cache is a real
  `Cache(model, max_num_tokens, layer_type=CacheLayer_fp16)`; `max_num_tokens` must be a
  multiple of 256.
- `Generator(model, cache, tokenizer)` (from `exllamav3.generator.generator`), then
  `generator.generate(prompt, max_new_tokens, sampler=GreedySampler())`.
- Greedy = `from exllamav3.generator.sampler import GreedySampler` (confirm exact import
  name; sampler lives under `exllamav3/generator/sampler/`).

Sketch:
```python
from exllamav3 import model_init, Tokenizer
from exllamav3.cache import Cache
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.generator.generator import Generator
from exllamav3.generator.sampler import GreedySampler  # verify name

MINI = "/mnt/nvme2n1/gallama2/models/GLM-5.2-full-mini-4layer"
model, config, _, tokenizer = model_init.init(args)   # args via model_init.parse_args, model_dir=MINI
# OR build Cache explicitly:
cache = Cache(model, max_num_tokens = 4096, layer_type = CacheLayer_fp16)
model.load("cuda", cache = cache)   # confirm load signature; may just be model_init already loads
gen = Generator(model, cache, tokenizer)
text = gen.generate("Hello", max_new_tokens = 64, sampler = GreedySampler(),
                    encode_special_tokens = True, decode_special_tokens = False)
```
(Resolve the exact `model_init`/`load` boilerplate by reading `exllamav3/model_init.py`
and how `eval/ppl.py` or `eval/perf.py` call it — don't guess. The minimodel uses the
GLM chat format `[gMASK]<sop>...`; `default_chat_prompt` in `glm5_moe_dsa.py` shows it.)

**Pass bar:** produces ~64 tokens with **no NaN/Inf, no NUL bytes, no repeated tokens,
no repeated newlines** (the project-wide degeneracy definition). Also: decode the same
prompt through `flash_attn_nc` and confirm the cache-path logits at the prompt-final
position agree top-1 with the no-cache path — this isolates the cache from the rest.

**If it fails:** the bug is almost certainly in `MLA.forward_cache` / the
`num_kv_heads`·`head_dim` cache-width assumption in `exllamav3/modules/mla.py`.

### Task 2 — Validate the QUANTIZED minimodel (the real remaining Phase-1 criterion)

Point Task 1's script at `GLM-5.2-exl3-3bpw-mini-4layer`. Same pass bar (non-degenerate
greedy generation). This is the last unchecked box in
`phase_1_minimodel_quant.md` "Success criteria".

If Task 1 passed but Task 2 produces garbage, the MLA math is right and the issue is
quantization-specific (calibration coverage, an HQ-bit assignment via
`optimizer_targets`/`qgroup`, or an export glitch) — re-examine `MLA.__init__` qmap/qgroup
grouping and `GlmMoeDsaModel.calibration_all_experts`.

### Task 3 — (Stretch) Golden HF reference fixture

Mirror the MiniMax golden-fixture discipline: fixed input token IDs, run HuggingFace
`GlmMoeDsaForCausalLM` (transformers 5.12) dense reference vs the EXL3 minimodel, record
generated token IDs / top-k logits / KLD at a 128-aligned and an odd length (e.g. 1024,
1025). First probe that the HF model loads + runs greedily before investing in the
fixture. This is a stretch goal; Tasks 1–2 are the gate for Phase 1.

---

## Done = Phase 1 complete

When Task 2 passes, all checkboxes in `GLM/phase_1_minimodel_quant.md` are satisfied
(Task 3 optional). Then:
1. Update `GLM/experiment_result.md` with the generation results (command, GPU, cache
   size, decode tokens, correctness symptoms, conclusion) — mandatory per AGENTS.md.
2. Commit on `glm5.2-phase1` in the worktree.
3. Phase 2 (MLA absorption + SM120 b12x kernels) becomes the next thing — see `PLAN.md`.

## Mandatory logging (AGENTS.md)

Every run (even failures) → append to `GLM/experiment_result.md`: date, code state,
command, model path + mode, GPU/`CUDA_VISIBLE_DEVICES`/allocator setting, cache size,
prefill/decode tokens, correctness result + symptoms, conclusion + next action.
