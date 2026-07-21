# Long-Context Output Matching Handover

Date: 2026-06-20
Repo: `/mnt/nvme2n1/gallama2/minimaxm3/exllamav3`

## Runtime requirements

For MiniMax-M3 ExLlamaV3 load/bench/debug runs in this repo, always use:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5
PYTHONPATH=.
```

For 64k context / 1024 decode tests, use reserve headroom:

```bash
--reserve-per-device 0,4,4,4,4,4
```

`--reserve-per-device 0,0,0,0,0,0` is too tight for 64k/1024 multi-mode runs; a dense+hybrid_qtile combined run completed dense then OOMed transitioning into hybrid_qtile with GPU1 nearly full.

## Current objective

Pause CUDA graph optimization and focus on **matching sparse output to dense output** at long context.

Plan after output matching is fixed/understood: move on to vision/product capability work.

## Recent relevant commits

```text
a8b2a82 Isolate cross-device hgemm graph capture failure
a27f870 Document failed hgemm graph capture fixes
113363f Record 64k long-context baseline
```

## CUDA graph status: pause this line of work

CUDA graph work is blocked for cross-device segment graphs by an upstream ExLlamaV3 extension issue:

- GitHub issue raised: https://github.com/turboderp-org/exllamav3/issues/230
- Minimal reproducer: `debug_cross_device_graph_capture.py`
- Same-device graph captures work.
- Cross-device second graph capture fails when graph contains `exllamav3_ext.hgemm`.
- This reproduces without loading a model.

Do not spend more time on cross-device PyTorch CUDA graph model integration until ExLlamaV3 responds or `ext.hgemm` has a graph-safe cross-device workaround.

Failed extension patch attempts already tried and reverted:

1. Skipping `cublasSetWorkspace(...)` during active stream capture.
2. Using ExLlamaV3-owned per-device cuBLAS handles instead of `at::cuda::getCurrentCUDABlasHandle()`.

Both still failed with the minimal hgemm reproducer. Source was reverted and extension rebuilt to baseline.

## 64k / 1024 baseline results

Script used: `bench_minimax_m3_sparse_attention.py`

Common final settings:

```bash
--cache-size 69632
--min-prompt-tokens 65536
--decode-tokens 1024
--reserve-per-device 0,4,4,4,4,4
--prefill-chunk-size 2048
--warmups 0
--repeats 1
```

Actual prompt length from the synthetic benchmark prompt:

- prompt tokens: 65549
- prefill tokens: 65548
- decode tokens: 1024

Results:

| Mode | Prefill | Decode | Output symptom |
|---|---:|---:|---|
| `dense` | 735.1 tok/s | 32.9 tok/s | bad repetitive `200020, 10, 10` / newline-like pattern |
| `hybrid` | 1083.7 tok/s | 33.1 tok/s | diverges immediately from dense; repeats mostly `82941, 32` |
| `hybrid_qtile` | 1091.7 tok/s | 33.0 tok/s | same bad sparse pattern; repeats mostly `82941, 32` |

Important interpretation:

- Dense itself is not a clean quality baseline for this synthetic 64k prompt + 1024 greedy decode. It also degenerates.
- But sparse modes are still incorrect relative to dense because they diverge from token 0 and repeat a different bad pattern.
- Do **not** call `hybrid` or `hybrid_qtile` successful at 64k until sparse outputs reconcile with dense.

Dense first tokens in the reserve-4 run:

```text
[194648, 4869, 6196, 1897, 4113, 45, 5130, 200020, 10, ...]
```

Hybrid / hybrid_qtile first tokens:

```text
[367, 1207, 32, 82941, 32, 82941, 32, ...]
```

## Useful commands

Dense 64k/1024 baseline:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 69632 --min-prompt-tokens 65536 --decode-tokens 1024 \
  --modes dense --reserve-per-device 0,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 0 --repeats 1
```

Hybrid 64k/1024:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 69632 --min-prompt-tokens 65536 --decode-tokens 1024 \
  --modes hybrid --reserve-per-device 0,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 0 --repeats 1
```

Hybrid qtile 64k/1024:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,0,2,1,3,5 PYTHONPATH=. \
  conda run -n exl_minimax python bench_minimax_m3_sparse_attention.py \
  --cache-size 69632 --min-prompt-tokens 65536 --decode-tokens 1024 \
  --modes hybrid_qtile --reserve-per-device 0,4,4,4,4,4 \
  --prefill-chunk-size 2048 --warmups 0 --repeats 1
```

## Recommended next steps: output matching first

Start by narrowing where sparse diverges from dense.

Suggested order:

1. **Use shorter decode for faster iteration**
   - Keep 64k prompt, but decode only 1-8 tokens.
   - Goal: confirm divergence happens at token 0, not after cache growth.

2. **Compare dense vs hybrid with saved token IDs**
   - Use `--modes dense,hybrid` only if memory allows.
   - If combined run OOMs, run modes separately and compare manually.
   - Consider adding a small helper script to compare two token files if needed.

3. **Test prompt lengths to find first failing context size**
   - Try 8k, 16k, 32k, 48k, 64k with decode 8 or 64.
   - Record whether hybrid matches dense first tokens.
   - This will show if failure is long-context threshold-related.

4. **Check prefill chunk size sensitivity**
   - For the same prompt length, compare chunk 1024, 2048, 4096.
   - Dense output changed between earlier reserve/chunk conditions, so chunking may affect numerical path or prompt construction/timing state.

5. **Investigate sparse decode parameters**
   - For `hybrid` / `hybrid_qtile`, inspect sparse top-k/indexer path around decode.
   - Key suspicion: sparse decode/prefill cache/indexer mismatch at long context, since sparse first token diverges immediately from dense.

6. **Only after sparse matches dense should performance claims be made**
   - At 64k, sparse prefill is much faster than dense (~1084-1092 tok/s vs 735 tok/s), but correctness currently fails.

## Experiment logging reminder

Per `AGENTS.md`, after every benchmark/correctness run, update `experiment_result.md` with:

- exact command
- model path and mode
- `CUDA_VISIBLE_DEVICES`, reserve/device split
- cache size, prompt/prefill tokens, decode tokens, prefill chunk size
- sparse knobs
- throughput/timing
- correctness result and output symptoms
- conclusion and next action

Do not report speed as success unless correctness is also recorded.

## Direction after output matching

Once dense/sparse output matching is fixed or the stable mode is clearly identified:

- Stop CUDA graph work unless ExLlamaV3 issue #230 is resolved.
- Move to vision capability work for the Jarvis-style assistant stack.
