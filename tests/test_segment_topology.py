"""
Unit tests for the segmented PP+TP topology parser and segment compiler.

These exercise the CPU-only logic (YAML parsing, layer-range/module-slice compilation, and all validation rules)
without needing GPUs or a real model. A real GPU load+correctness test is run separately via the bench script.
"""
import os
import sys
import types
import tempfile
import pytest

# Allow running from repo root without install
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exllamav3.model.model_segmented import (
    parse_segment_topology,
    compile_segments,
    _num_inner_layers,
    SegmentSpec,
)


def _mock_module(layer_idx=None, has_kv=True, logits=False, key="m"):
    m = types.SimpleNamespace()
    m.layer_idx = layer_idx
    m.key = key
    # all_cache_modules returns a non-empty list when this module owns KV cache
    m.all_cache_modules = (lambda: [object()]) if has_kv else (lambda: [])
    m.caps = {"logits_output": True} if logits else {}
    return m


def _mock_model(num_inner, epilog=("norm", "lm_head")):
    """
    Build a mock model mimicking the MiniMax-M3 module layout:

        modules[0]                       = embedding   (no layer_idx)
        modules[1 .. num_inner]          = transformer layers 0..num_inner-1 (layer_idx set, KV-bearing)
        modules[num_inner+1]             = norm        (no layer_idx, no KV)
        modules[num_inner+2]             = lm_head     (no layer_idx, logits_output)
    """
    modules = [_mock_module(layer_idx=None, has_kv=False, key="embed")]
    first_block = 1
    for i in range(num_inner):
        modules.append(_mock_module(layer_idx=i, has_kv=True, key=f"layer{i}"))
    last_kv_module_idx = len(modules) - 1  # index of last transformer layer
    for name in epilog:
        is_lm = name == "lm_head"
        modules.append(_mock_module(layer_idx=None, has_kv=False, logits=is_lm, key=name))

    # fwd_modules: (module, instance, idx) like the non-relayered prepare_layer_map output
    fwd_modules = [(m, 0, idx) for idx, m in enumerate(modules)]

    cfg = types.SimpleNamespace(num_hidden_layers=num_inner, hidden_size=4096)
    model = types.SimpleNamespace(
        modules=modules,
        fwd_modules=fwd_modules,
        first_block_idx=first_block,
        last_kv_module_idx=last_kv_module_idx,
        config=cfg,
    )
    return model


def _write_yaml(tmp_path, doc):
    p = os.path.join(tmp_path, "topo.yaml")
    with open(p, "w") as f:
        f.write(doc)
    return p


# ------------------------------------------------------------------------------------------------------
# num_inner_layers
# ------------------------------------------------------------------------------------------------------

def test_num_inner_layers_from_indices():
    m = _mock_model(4)
    assert _num_inner_layers(m) == 4
    m60 = _mock_model(60)
    assert _num_inner_layers(m60) == 60


# ------------------------------------------------------------------------------------------------------
# parser
# ------------------------------------------------------------------------------------------------------

def test_parse_basic_two_segment():
    doc = """
segments:
  - kind: tp
    name: front
    devices: [0, 1]
    layers: [0, 40]
    output_device: 0
    options: {moe_tensor_split: true, tp_backend: nccl, tp_dev_limits: {attn: 2, moe: 2}}
  - kind: ls
    name: tail
    devices: [4]
    layers: [40, 60]
    include_epilog: true
"""
    with tempfile.TemporaryDirectory() as d:
        p = _write_yaml(d, doc)
        specs = parse_segment_topology(p)
    assert len(specs) == 2
    assert specs[0].kind == "tp"
    assert specs[0].layers == (0, 40)
    assert specs[0].devices == [0, 1]
    assert specs[0].output_device == 0
    assert specs[0].options["moe_tensor_split"] is True
    assert specs[0].options["tp_backend"] == "nccl"
    assert specs[0].options["tp_dev_limits"] == {"attn": 2, "moe": 2}
    assert specs[1].kind == "ls"
    assert specs[1].include_epilog is True


def test_parse_rejects_bad_kind():
    doc = "segments:\n  - {kind: pp, devices: [0], layers: [0, 4], include_epilog: true}\n"
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(ValueError, match="kind"):
            parse_segment_topology(_write_yaml(d, doc))


def test_parse_rejects_missing_segments():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.yaml")
        open(p, "w").write("foo: bar\n")
        with pytest.raises(ValueError):
            parse_segment_topology(p)


# ------------------------------------------------------------------------------------------------------
# compiler: happy paths
# ------------------------------------------------------------------------------------------------------

def test_compile_mini4_tp_then_ls():
    model = _mock_model(4)
    specs = [
        SegmentSpec("tp", "front", (0, 2), [0, 1], 0, None, {"moe_tensor_split": True, "tp_backend": "nccl"}),
        SegmentSpec("ls", "tail", (2, 4), [2], None, True, {}),
    ]
    segs = compile_segments(model, specs)
    assert len(segs) == 2

    # segment 0 owns the embedding + inner layers 0,1 -> modules indices 0,1,2
    assert segs[0].modules == model.modules[0:3]
    assert [e[2] for e in segs[0].fwd_modules] == [0, 1, 2]
    assert segs[0].kind == "tp"
    assert segs[0].is_last is False
    # regional last KV idx within the slice = index 2 (layer1)
    assert segs[0].last_kv_idx == 2

    # segment 1 owns inner layers 2,3 + epilog -> modules indices 3,4,5,6
    assert segs[1].modules == model.modules[3:7]
    assert [e[2] for e in segs[1].fwd_modules] == [3, 4, 5, 6]
    assert segs[1].is_last is True
    # last KV idx within slice = index 1 (layer3 is modules[4], slice-relative index 1)
    assert segs[1].last_kv_idx == 1


def test_compile_default_epilog_on_last():
    model = _mock_model(4)
    specs = [
        SegmentSpec("ls", "a", (0, 2), [0], None, None, {}),
        SegmentSpec("ls", "b", (2, 4), [1], None, None, {}),  # include_epilog None -> defaults True
    ]
    segs = compile_segments(model, specs)
    # last segment includes epilog (modules indices 3..6)
    assert segs[1].modules == model.modules[3:7]


def test_compile_three_segment_tp_ls_ls():
    # Single TP segment (front) + two ls segments (middle, tail with epilog). This is the supported
    # multi-segment shape: the TP segment may be placed anywhere; only one tp segment is allowed.
    model = _mock_model(60)
    specs = [
        SegmentSpec("tp", "front", (0, 40), [0, 1], 0, None, {}),
        SegmentSpec("ls", "mid", (40, 50), [2], None, None, {}),
        SegmentSpec("ls", "tail", (50, 60), [3], None, True, {}),
    ]
    segs = compile_segments(model, specs)
    assert len(segs) == 3
    assert segs[0].modules == model.modules[0:41]   # embed + layers 0..39
    assert segs[1].modules == model.modules[41:51]  # layers 40..49
    assert segs[2].modules == model.modules[51:63]  # layers 50..59 + norm + lm_head
    assert segs[2].is_last is True


# ------------------------------------------------------------------------------------------------------
# compiler: validation errors
# ------------------------------------------------------------------------------------------------------

def test_compile_rejects_gpu_reuse():
    model = _mock_model(4)
    specs = [
        SegmentSpec("tp", "a", (0, 2), [0, 1], 0, None, {}),
        SegmentSpec("ls", "b", (2, 4), [1], None, True, {}),  # GPU 1 reused
    ]
    with pytest.raises(ValueError, match="reused"):
        compile_segments(model, specs)


def test_compile_rejects_noncontiguous_layers():
    model = _mock_model(4)
    specs = [
        SegmentSpec("tp", "a", (0, 1), [0, 1], 0, None, {}),
        SegmentSpec("ls", "b", (2, 4), [2], None, True, {}),  # gap at layer 1
    ]
    with pytest.raises(ValueError, match="contiguous"):
        compile_segments(model, specs)


def test_compile_rejects_incomplete_coverage():
    model = _mock_model(4)
    specs = [
        SegmentSpec("tp", "a", (0, 2), [0, 1], 0, None, {}),
        SegmentSpec("ls", "b", (2, 3), [2], None, True, {}),  # only covers up to layer 3 (need 4)
    ]
    with pytest.raises(ValueError, match="cover every inner layer"):
        compile_segments(model, specs)


def test_compile_rejects_first_segment_not_starting_at_zero():
    model = _mock_model(4)
    specs = [
        SegmentSpec("tp", "a", (1, 3), [0, 1], 0, None, {}),
        SegmentSpec("ls", "b", (3, 4), [2], None, True, {}),
    ]
    with pytest.raises(ValueError, match="start at layer 0"):
        compile_segments(model, specs)


def test_compile_rejects_epilog_on_nonlast():
    model = _mock_model(4)
    specs = [
        SegmentSpec("tp", "a", (0, 2), [0, 1], 0, True, {}),  # epilog on first segment
        SegmentSpec("ls", "b", (2, 4), [2], None, True, {}),
    ]
    with pytest.raises(ValueError, match="only valid on the last segment"):
        compile_segments(model, specs)


def test_compile_rejects_last_without_epilog():
    model = _mock_model(4)
    specs = [
        SegmentSpec("tp", "a", (0, 2), [0, 1], 0, None, {}),
        SegmentSpec("ls", "b", (2, 4), [2], None, False, {}),  # no epilog -> orphans norm/lm_head
    ]
    with pytest.raises(ValueError, match="epilog"):
        compile_segments(model, specs)


def test_compile_rejects_output_device_not_in_devices():
    model = _mock_model(4)
    specs = [
        SegmentSpec("tp", "a", (0, 2), [0, 1], 5, None, {}),  # output_device 5 not in [0,1]
        SegmentSpec("ls", "b", (2, 4), [2], None, True, {}),
    ]
    with pytest.raises(ValueError, match="output_device"):
        compile_segments(model, specs)


def test_compile_rejects_multiple_tp_segments():
    # Only a single tensor-parallel segment is currently supported: the TP output device runs in-process as a
    # pseudo-worker, so the main process holds a rank in that segment's process group. A second TP segment would
    # need a second in-process output rank bound to a different CUDA device, which one process cannot do.
    model = _mock_model(4)
    specs = [
        SegmentSpec("tp", "front", (0, 1), [0, 1], 0, None, {}),
        SegmentSpec("tp", "mid", (1, 2), [2, 3], 2, None, {}),
        SegmentSpec("ls", "tail", (2, 4), [4], None, True, {}),
    ]
    with pytest.raises(ValueError, match="at most one tensor-parallel"):
        compile_segments(model, specs)


def test_compile_single_tp_segment_compiles():
    # With exactly one TP segment the validated in-process pseudo-worker fast path is used.
    model = _mock_model(4)
    specs = [
        SegmentSpec("tp", "front", (0, 2), [0, 1], 0, None, {}),
        SegmentSpec("ls", "tail", (2, 4), [2], None, True, {}),
    ]
    segs = compile_segments(model, specs)
    assert segs[0].kind == "tp"
    assert segs[1].kind == "ls"


def test_compile_rejects_empty_layer_range():
    model = _mock_model(4)
    specs = [
        SegmentSpec("tp", "a", (0, 0), [0, 1], 0, None, {}),  # empty
        SegmentSpec("ls", "b", (0, 4), [2], None, True, {}),
    ]
    with pytest.raises(ValueError):
        compile_segments(model, specs)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
