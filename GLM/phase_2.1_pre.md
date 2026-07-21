# Phase 2.1-pre — Isolate a b12x-capable environment (`exl_glm`)

**Status:** DONE (2026-06-24). All success criteria pass; see "What actually happened" below.
Companion docs: `PLAN.md` (Phase 2.1), `FINDINGS.md` §3 (b12x), `phase_1.1.md`.

## Why this phase exists

Phase 2.1 wants b12x as the **SM120 absorbed-MLA fast backend** for the RTX 6000 Pros / 5090.
b12x is currently **unusable** from `exl_minimax`:

- b12x is not even importable there (`ModuleNotFoundError: No module named 'b12x'`).
- b12x requires `torch>=2.12.0` + `nvidia-cutlass-dsl>=4.5.2`; `exl_minimax` has
  `torch 2.11.0+cu128` + `cutlass-dsl 4.3.4`.
- `exl_minimax` is shared with the MiniMax-M3 quant that is **running right now on the two
  RTX 6000 Pros** — we must not upgrade torch in it.

So we clone it into an isolated `exl_glm` env and bring b12x up there. This phase is **env-only**:
no model loads, no GPU runs, **no use of the RTX 6000 Pros**.

## Ground rules

- **CUDA stays 12.8.** The rig's toolkit is `/usr/local/cuda-12.8` (`CUDA_HOME` already set,
  `nvcc 12.8.61`). All wheels are `cu128`.
- **No RTX 6000 usage.** Env build is pure CPU (nvcc/pip); validation imports don't need a GPU.
- Clone of `exl_minimax` preserves every working exllamav3 dep; we only overlay torch 2.12, the
  cutlass-dsl stack, b12x, and a flash-attn rebuilt against the new torch ABI.

## Verified source facts (2026-06-24)

```
exl_minimax:  python 3.12.12, torch 2.11.0+cu128, cutlass-dsl 4.3.4,
              flash_attn 2.8.3+cu128torch2.11, triton 3.6.0, xformers 0.0.35,
              cuda-python 13.1.1, ninja 1.13.0  →  env size 13 GB
toolkit:      /usr/local/cuda-13.2, nvcc 13.2.51  (also 12.8 at /usr/local/cuda-12.8)
driver:       595.71.05  (>=580 → CUDA 13.x supported)
hardware:     48 cores, ~109 GiB free RAM
torch 2.12:   cu128 index tops out at 2.11.0; torch 2.12.1+cu132 available, matches system
wheels avail: nvidia-cutlass-dsl-libs-cu13 4.5.2
b12x pyproject deps:
  torch>=2.12.0 ; cuda-python ; nvidia-cutlass-dsl>=4.5.2 ;
  nvidia-cutlass-dsl-libs-base>=4.5.2 ; nvidia-cutlass-dsl-libs-cu13>=4.5.2 ;
  apache-tvm-ffi>=0.1.6,!=0.1.8,!=0.1.8.post0,<0.2 ; rich>=13 ;
  transformers>=4.51 ; safetensors>=0.6
b12x source:  /mnt/nvme2n1/gallama2/minimaxm3/b12x  (editable install)
```

## Steps

### Step 1 — Clone the env
```bash
conda create --name exl_glm --clone exl_minimax
```
~13 GB copy. Result is a byte-identical `exl_glm`.

### Step 2 — Overlay torch 2.12.1+cu132
```bash
PY=/home/remichu/miniconda3/envs/exl_glm/bin/python
$PY -m pip install --upgrade "torch==2.12.1+cu132" \
  --index-url https://download.pytorch.org/whl/cu132
```
This replaces `2.11.0+cu128`. Confirm `torch.version.cuda == 13.2`. (cu128 index tops out at
2.11.0; b12x needs torch>=2.12, which is CUDA-13 only — see Ground rules.)

### Step 3 — cutlass-dsl stack + apache-tvm-ffi (b12x deps)
```bash
$PY -m pip install \
  "nvidia-cutlass-dsl>=4.5.2" \
  "nvidia-cutlass-dsl-libs-base>=4.5.2" \
  "nvidia-cutlass-dsl-libs-cu13>=4.5.2" \
  "apache-tvm-ffi>=0.1.6,!=0.1.8,!=0.1.8.post0,<0.2"
```
(Other b12x deps — cuda-python, rich, transformers, safetensors — already satisfied by the clone.)

### Step 4 — Install b12x (editable, from source)
```bash
$PY -m pip install -e /mnt/nvme2n1/gallama2/minimaxm3/b12x
```
Editable so we can patch/reference the MLA API while wiring Phase 2.1.

### Step 5 — Rebuild flash-attn 2.x from source against torch 2.12
The old wheel was compiled for the torch 2.11 ABI and will not import against 2.12, so it must be
rebuilt. Build for exactly the three SM families on the rig to keep compile time down, and use
all 48 cores:
```bash
cd /tmp   # keep build dir off small filesystems
CUDA_HOME=/usr/local/cuda-13.2 \
TORCH_CUDA_ARCH_LIST="8.6 8.9 12.0" \
MAX_JOBS=24 \
$PY -m pip install flash-attn --no-build-isolation --no-build-isolation-package flash-attn
```
- `CUDA_HOME=/usr/local/cuda-13.2` → compile FA2 against the cu132 toolkit (must match torch).
- `--no-build-isolation` → uses the env's torch 2.12 headers (required).
- `TORCH_CUDA_ARCH_LIST="8.6 8.9 12.0"` → 3090 (SM86), 4090 (SM89), 6000Pro/5090 (SM120).
  Skipping the default full arch list is the main compile-time win.
- `MAX_JOBS=24` → conservative-but-parallel. The constraint for "hanging the PC" is RAM/swap,
  not cores (48 available, ~109 GiB RAM free). FA2 kernels spike ~2–3 GiB/job, so 24 jobs
  caps peak at ~50–72 GiB worst case and leaves 35+ GiB headroom for the OS + the running
  MiniMax quant — while still ~3–4× faster than the no-spec serial path. Bump to 32 only if
  free RAM stays >100 GiB throughout; drop to 16 if the box goes sluggish.
- Expect ~30–60 min. CUDA 13 FA2 builds occasionally need a recent flash-attn release; if the
  latest fails to compile, try the newest tagged version (`flash-attn==2.9.x`) explicitly.

### Step 6 — Verify (no GPU needed)
```bash
$PY - <<'PY'
import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
import flash_attn; print("flash_attn", flash_attn.__version__)
import b12x; print("b12x OK", b12x.__file__)
from b12x.attention.mla.api import sparse_mla_decode_forward, sparse_mla_extend_forward
print("b12x MLA API import OK")
PY
```
- `import b12x` runs the cute-DSL runtime patches and works on any device.
- Kernel JIT-launch only succeeds on **SM120**; that runtime test is deferred to Phase 2.1 proper
  (and must use the 5090/6000s when they are free, never while the quant runs).

## Success criteria

- [x] `conda env list` shows `exl_glm`; `exl_minimax` untouched (still torch 2.11.0+cu128).
- [x] `exl_glm`: torch 2.12.1+cu132, `version.cuda == 13.2`, `cuda.is_available()` True.
- [x] `import b12x` + `b12x.attention.mla.api` import succeeds.
- [x] `import flash_attn` succeeds against torch 2.12 — **no rebuild needed** (2.8.3 ABI-compatible).
- [x] exllamav3 imports from the worktree under `exl_glm` and `GlmMoeDsaForCausalLM` is registered.
- [x] `exllamav3_ext` rebuilt against torch 2.12 (JIT, cached under `~/.cache/torch_extensions/py312_cu132`).
- [x] Results logged in `GLM/experiment_result.md`.

## What actually happened (2026-06-24)

The plan was mostly right; three surprises, two of them shortcuts:

1. **CUDA 12.8 is impossible for b12x** (not a typo). b12x needs `torch>=2.12`; torch 2.12 ships only
   as cu130/cu132 (the cu128 index tops out at 2.11.0). So `exl_glm` moved to **cu132 / torch 2.12.1**,
   matching the already-installed system toolkit `/usr/local/cuda-13.2` (nvcc 13.2.51, driver 595.71).
   `exl_minimax` stays cu128/torch2.11 — the two are isolated conda envs that never share a process.
2. **flash-attn did NOT need rebuilding.** The existing `flash_attn 2.8.3` (tagged `+cu128torch2.11`)
   imports *and runs* correctly under torch 2.12 (`flash_attn_func` verified on cuda). Step 5 was
   skipped entirely — saved the ~30–60 min source compile.
3. **The real blocker was a corrupted cutlass-dsl install, not a version mismatch.** The `Field`
   import error in PLAN.md was actually `nvidia-cutlass-dsl-libs-base` shipping without its
   `nvidia_cutlass_dsl.pth` path hook AND its `cutlass/__init__.py` (the 4.3.4→4.5.2 upgrade had
   clobbered them), so `import cutlass` resolved to a bare namespace package with no symbols.
   `pip install --force-reinstall --no-deps nvidia-cutlass-dsl-libs-base==4.5.2` restored both files.
4. **`exllamav3_ext` (exl3's own C++ extension) HAD to be rebuilt** for torch 2.12 — it failed with
   `undefined symbol at::cuda::getCurrentCUDABlasHandleHandle` (torch 2.11 ABI). Additionally, the
   cloned env's editable `exllamav3` install pointed at the **main repo (master, no GLM code)**
   stale `.so`; re-pointed it at the worktree with `pip install -e . --force-reinstall --no-deps`,
   which also registers the GLM arch. The extension JIT-compiles on first import and is cached.

Two extra fixes during the torch overlay (auto-resolved by pip but worth noting): realigned
`cuda-bindings` to 13.1.1 (cuda-python needs `~=13.1.1`) and bumped `torchvision` to 0.27.1+cu132
(the cloned 0.26.0+cu128 was stale; not imported by exl3/b12x core but refreshed to avoid a latent
broken import).

## What this phase does NOT do

- No model load, no minimodel forward, no attention path work → Phase 2.1.
- No b12x kernel launch test (needs a free SM120 GPU; deferred).
- Does not touch `exl_minimax` (quant host).

## Risks / notes

- **flash-attn vs torch 2.12 ABI.** If `flash-attn` source fails to build against 2.12, fall back to
  the latest flash-attn release or pin to a torch 2.12-compatible FA version. Do not roll torch back
  (b12x needs ≥2.12).
- **b12x is SM120-only at runtime.** Import works everywhere; kernels do not. The Ampere fallback
  for Phase 2.1 is the torch absorbed-MLA path, not b12x (see PLAN.md Phase 2.1/2.2).
- **cu132 vs cu128.** `exl_minimax` stays cu128/torch2.11 (quant host). `exl_glm` is cu132/torch2.12
  because b12x cannot exist on cu128. The two never share a process, so the CUDA-version split is
  safe; the system toolkits 12.8 and 13.2 coexist in `/usr/local`.
- **MAX_JOBS OOM / sluggish.** FA2 can spike >2 GiB/job. `MAX_JOBS=24` chosen to keep the box
  responsive during the running quant. Drop to 16 if the PC gets sluggish; the build still completes.
- **No RTX 6000 usage during this phase** — they are quanting.
