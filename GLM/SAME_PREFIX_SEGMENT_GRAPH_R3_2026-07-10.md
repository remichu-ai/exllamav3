# R3 same-prefix eager versus segment-graph probe

R3 run 2 proved that bad production generation can occur while every full-
indexer selection matches the same-device GPU `torch.topk` reference. The next
boundary is the outer segment graph versus the faithful eager layer loop.

`GLM/probe_same_prefix_segment_graph.py` removes accepted prefill nondeterminism
from that comparison:

1. prefill the fixed 32768-token WikiText R2 context once;
2. teacher-force the next 256 fixed tokens with the outer graph disabled and
   retain full output logits on CPU;
3. rewind only the 256 append-only indexer/gather decode rows and run a second
   eager branch as a mandatory rewind/control check;
4. rewind again and run a third warmed eager branch, comparing it directly to
   eager branch 2 to exclude first-replay/JIT and pass-order effects;
5. rewind again, preserving the
   exact prompt prefix, cache allocation, block table, and indexer prefix;
6. overwrite the same 256 cache rows through the production segment graph;
7. compare graph directly against warmed eager branch 3 using target NLL,
   argmax, top-20 overlap, cosine, and absolute logit deltas
   at every token.

The diagnostic gate is predeclared before the first run:

- all values finite;
- mean graph-minus-eager NLL <= 0.02 nat/token;
- median absolute NLL delta <= 0.05 nat;
- p95 absolute NLL delta <= 0.50 nat;
- graph/eager argmax agreement >= 0.95.

These are localization thresholds, not a production promotion gate. A failure
attributes path drift to graph execution only when the warmed eager2-to-eager3
control passes the same thresholds; a graph pass pushes
the background flake earlier into prefill state/allocation. The probe reports
the one common prefill throughput and both branch decode throughputs, but full-
logit D2H makes them diagnostic rather than performance baselines.

For device localization, pass `--isolate-segment-devices 0,1,2,3,4`. After
the exact warmed eager control, the probe first exercises the outer dispatch
with every segment forced eager, then repeats the same teacher slice five times
with only one listed CUDA segment graphed per branch. This separates dispatch /
hidden-transfer corruption from a specific graph core without another model
load or another nondeterministic prefill.

Isolation artifacts are checkpointed after the warmed control, after the all-
eager dispatch control, immediately before each graph branch, and after every
completed branch. Use `--graph-devices 1` (for example) to run only an ordered
subset while `--isolate-segment-devices 0,1,2,3,4` continues to define the full
five-device eager universe. This makes a device-side assert attributable from
the last persisted `isolation_status`.

The cuda:1-only gate exposed a separate graph-boundary requirement. A segment
that begins on shared-indexer layers must copy the preceding segment's live
selection into a fixed-address tensor before warmup/capture and restore that
tensor before every captured Python traversal. After replay, Python cannot see
the full-indexer assignments that occurred inside the CUDA graph, so the graph
state must explicitly republish its last full-indexer output into
`params["_glm_dsa_topk"]` for the next LS segment. The candidate implementation
is gated by the same production outer graph and is being validated with the
cuda:1 same-prefix probe before any promotion claim.

`--compare-topk` retains only the warmed eager full-layer selection tensors in
memory and compares each subsequent branch in-process. The artifact records
exact unordered-set parity, live-length bounds, per-layer counts, and the first
mismatch across all 256x21 full-indexer records; it does not serialize the ~44
MiB reference tensor set. This distinguishes score/projection drift from later
MLP/attention graph numerics without the R1 oracle's full-score disk overhead.

Two discrimination controls avoid conflating capture with kernel choice or
state races:

- `--bc-control-devices 0` adds an all-eager outer-dispatch branch while forcing
  `disable_gated_mlp_bc=True` and `EXL_BSM_DISABLE_BC=1` only for cuda:0. It
  therefore matches the default graph's MLP kernel choice without graph capture.
  Add `--repeat-bc-control-passes 2` to bit-compare three consecutive BC-disabled
  eager passes from the same prefix and determine whether that kernel choice is
  itself nondeterministic.
- `--repeat-graph-devices 0 --repeat-graph-passes 2` retains the first cuda:0
  graph logits, rewinds the same prefix, and reuses the already captured graph
  twice. It bit-compares capture-run -> replay 1 and replay 1 -> replay 2
  separately over all 256 full logit rows and NLL values. The second comparison
  removes the one-time capture/warmup transition confound.

For the token-0 state-bug autopsy, add `--teacher-tokens 1 --compare-topk
--trace-replay-state`. Before each selected graph replay, the probe poisons the
expected paged-latent and indexer-K destination row on that device; after the
forward it requires every row to be finite and every live `T/cs`, score length,
index position, indexer length, and cached-selection position to match the live
token. It also snapshots the segment input/output, every full-indexer selection,
and the segment's published versus last-full-layer top-k. Consecutive repeats
then report whether identical segment inputs produced identical outputs, where
the first selection diverged, whether the published boundary tensor was current,
and whether either cache write missed its live destination.

`--trace-graph-layers 0,1,2` additionally records fixed graph-pool snapshots at
six ordered TransformerBlock boundaries for those layers: layer input,
attention norm/output, MLP norm/output, and layer output. The copies are part of
the diagnostic capture and update on every replay; only the one-token autopsy
should use them. Consecutive branches report the first non-exact stage, allowing
an exact segment input to be narrowed to attention versus routed/shared MLP
without splitting devices or serializing the whole model.

For traced MLA layers, the same option also inserts ordered snapshots at the
sparse-attention internals: projected Q, selected top-k, gathered latent, QK
scores, softmax, PV, the assembled `out_pv`, value decompression, and `o_proj`.
This is intentionally capture-only diagnostic code; it identifies the first
workspace whose replay contents differ while preserving the exact live cache
and selection protocol assertions.

`GLM_IDX_TOPK_CANONICAL_ORDER=1` is the targeted correctness A/B for the ExLlama
selector's unordered atomic fill. Under an outer segment graph it sorts the
selected int32 positions numerically before sparse gather. This leaves the set
unchanged but fixes gather/PV reduction order; it must pass steady replay,
256-token NLL/generation, and speed gates before any default change.

## 2026-07-11 captured-torch-topk continuation result

The initial continuation localized the failure to graph composition: cuda:2
alone (RTX 5090, layers 59-67) passed, while both cuda:1+2 and non-adjacent
cuda:0+2 pairs failed at essentially the same scale. The first interpretation
was numerical amplification across indexer decisions, but the later paired
stage trace supersedes that conclusion.

An in-process comparison reused the exact same warmed cuda:0 graph in both
arms, then ran cuda:2 eager in the reference and graphed in the candidate.
Cuda:2 input, Q-a, Q-a norm, Q-b, absorbed Q, and raw RoPE-Q were exact. The
first difference was the position tensor consumed by RoPE: it was corrupted by
`1,797,418,880`, causing rotated-Q to differ by `28.28125`. Normal segmented
decode let an upstream graph replace `params["positions"]` with its device-local
static tensor, then a later graph mistakenly used that tensor as its live
source. Cuda:2-only passed precisely because there was no upstream graph to
mutate it.

`_forward_ls_graphed` now preserves the caller's original position source for
the whole multi-device traversal and restores the params afterward, matching
the protection that already existed in the target-verify graph path. The paired
rerun passed at `-0.000098` mean NLL regression and exact argmax; positions and
all traced attention stages were exact. The small remaining MLP-path delta
disappeared when raw BC kernels were captured: the full 256-token all-segment
R3 gate was bit-exact (zero NLL/logit delta, 1.000 argmax agreement) and graph
decode measured `26.29` versus `23.74 tok/s` in the full-logit diagnostic.

The objective R2 candidate passed every teacher-forced quality bound but did
not pass the fixed free-generation diversity gate (`distinct-4 0.6759`,
`distinct-8 0.8434`). The text was readable but repetitive; the stored eager
reference also misses the distinct-4 threshold, so this fixture has limited
absolute-gate resolution, but thresholds must not be relaxed after seeing the
candidate. Production sparse decode at 32k+ therefore remains eager
(`GLM_DECODE_SEGMENT_GRAPH=0`) pending a clean multi-fixture generation gate.
The investigation does not implicate `torch.topk` and gives no reason to replace
it with TileLang.
