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
import torch

# Allow running from repo root without install
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exllamav3.model.model_segmented import (
    parse_segment_topology,
    compile_segments,
    _num_inner_layers,
    _pipeline_reused_devices,
    Model_SegmentedMixin,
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


def test_parse_ep_island_options():
    doc = """
segments:
  - kind: ep
    name: island
    devices: [0, 1]
    layers: [0, 4]
    output_device: 0
    include_epilog: true
    options: {owner_device: 0, peer_device: 1, split_expert: 128}
"""
    with tempfile.TemporaryDirectory() as d:
        spec = parse_segment_topology(_write_yaml(d, doc))[0]
    assert spec.kind == "ep"
    assert spec.output_device == 0
    assert spec.options["owner_device"] == 0
    assert spec.options["peer_device"] == 1
    assert spec.options["split_expert"] == 128
    assert spec.options["duplicate_peer"] is False


def test_parse_ep_peer_duplicate_options():
    doc = """
segments:
  - kind: ep
    name: island
    devices: [0, 1]
    layers: [0, 4]
    output_device: 0
    include_epilog: true
    options: {owner_device: 0, peer_device: 1, split_expert: 128, duplicate_peer: true}
"""
    with tempfile.TemporaryDirectory() as d:
        spec = parse_segment_topology(_write_yaml(d, doc))[0]
    assert spec.options["parallel"] == "experts"
    assert spec.options["split_expert"] == 128
    assert spec.options["duplicate_peer"] is True


def test_parse_ep_multi_peer_partitions():
    doc = """
segments:
  - kind: ep
    name: island
    devices: [0, 1, 2, 3]
    layers: [0, 4]
    output_device: 0
    include_epilog: true
    options:
      owner_device: 0
      peer_devices: [1, 2, 3]
      expert_partition_widths: [48, 70, 69, 69]
      force_cpu_bounce: true
"""
    with tempfile.TemporaryDirectory() as d:
        spec = parse_segment_topology(_write_yaml(d, doc))[0]
    assert spec.output_device == 0
    assert spec.options["peer_devices"] == [1, 2, 3]
    assert spec.options["expert_partition_widths"] == [48, 70, 69, 69]
    assert spec.options["force_cpu_bounce"] is True


def test_parse_rejects_multi_peer_without_partitions():
    doc = """
segments:
  - kind: ep
    devices: [0, 1, 2]
    layers: [0, 4]
    include_epilog: true
"""
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(ValueError, match="expert_partition_widths"):
            parse_segment_topology(_write_yaml(d, doc))


def test_parse_allows_zero_owner_expert_partition():
    doc = """
segments:
  - kind: ep
    devices: [0, 1, 2]
    layers: [0, 4]
    include_epilog: true
    options: {expert_partition_widths: [0, 128, 128]}
"""
    with tempfile.TemporaryDirectory() as d:
        spec = parse_segment_topology(_write_yaml(d, doc))[0]
    assert spec.options["expert_partition_widths"] == [0, 128, 128]


def test_parse_ep_selected_layer_range():
    doc = """
segments:
  - kind: ep
    name: island
    devices: [0, 1]
    layers: [0, 8]
    output_device: 0
    include_epilog: true
    options:
      owner_device: 0
      peer_device: 1
      split_expert: 128
      selected_layer_range: [5, 6]
"""
    with tempfile.TemporaryDirectory() as d:
        spec = parse_segment_topology(_write_yaml(d, doc))[0]
    assert spec.options["selected_layer_range"] == (5, 6)


def test_parse_rejects_ep_selected_layer_range_outside_segment():
    doc = """
segments:
  - kind: ep
    devices: [0, 1]
    layers: [2, 8]
    include_epilog: true
    options: {selected_layer_range: [1, 2]}
"""
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(ValueError, match="must be inside segment layers"):
            parse_segment_topology(_write_yaml(d, doc))


def test_parse_allows_verifier_only_duplicate_ep_peer_reuse():
    doc = """
segments:
  - kind: ep
    devices: [0, 1]
    layers: [0, 2]
    options: {duplicate_peer: true, reuse_peer_in_later_ls: true}
  - kind: ls
    devices: [1]
    layers: [2, 4]
    include_epilog: true
"""
    with tempfile.TemporaryDirectory() as d:
        specs = parse_segment_topology(_write_yaml(d, doc))
    assert specs[0].options["duplicate_peer"] is True
    assert specs[0].options["reuse_peer_in_later_ls"] is True


def test_parse_rejects_ep_channel_parallelism():
    doc = """
segments:
  - kind: ep
    name: island
    devices: [0, 1]
    layers: [0, 4]
    output_device: 0
    include_epilog: true
    options: {owner_device: 0, peer_device: 1, parallel: channels, split_channel: 1024}
"""
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(ValueError, match="must be 'experts'"):
            parse_segment_topology(_write_yaml(d, doc))


def test_parse_rejects_ep_without_two_distinct_devices():
    doc = """
segments:
  - kind: ep
    devices: [0]
    layers: [0, 4]
    include_epilog: true
"""
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(ValueError, match="two distinct"):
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


def test_compile_allows_no_dup_ep_peer_in_following_ls():
    model = _mock_model(4)
    specs = [
        SegmentSpec(
            "ep", "island", (0, 2), [0, 1], 0, None,
            {
                "parallel": "experts",
                "owner_device": 0,
                "peer_device": 1,
                "duplicate_peer": False,
                "reuse_peer_in_later_ls": True,
            },
        ),
        SegmentSpec("ls", "peer_layers", (2, 4), [1], None, True, {}),
    ]
    segs = compile_segments(model, specs)
    assert [seg.devices for seg in segs] == [[0, 1], [1]]


def test_compile_allows_duplicate_ep_peer_in_following_ls():
    model = _mock_model(4)
    specs = [
        SegmentSpec(
            "ep", "island", (0, 2), [0, 1], 0, None,
            {
                "parallel": "experts",
                "owner_device": 0,
                "peer_device": 1,
                "duplicate_peer": True,
                "reuse_peer_in_later_ls": True,
            },
        ),
        SegmentSpec("ls", "peer_layers", (2, 4), [1], None, True, {}),
    ]
    segs = compile_segments(model, specs)
    assert [seg.devices for seg in segs] == [[0, 1], [1]]


def test_compile_allows_no_dup_ep_peer_reuse_after_intervening_segment():
    model = _mock_model(6)
    specs = [
        SegmentSpec(
            "ep", "island", (0, 2), [0, 1], 0, None,
            {
                "parallel": "experts",
                "owner_device": 0,
                "peer_device": 1,
                "duplicate_peer": False,
                "reuse_peer_in_later_ls": True,
            },
        ),
        SegmentSpec("ls", "middle", (2, 4), [2], None, None, {}),
        SegmentSpec("ls", "peer_layers", (4, 6), [1], None, True, {}),
    ]
    segs = compile_segments(model, specs)
    assert [seg.devices for seg in segs] == [[0, 1], [2], [1]]


def test_pipeline_reused_devices_includes_ep_peer_owned_by_later_ls():
    segments = [
        types.SimpleNamespace(devices=[0]),
        types.SimpleNamespace(devices=[1, 5]),
        types.SimpleNamespace(devices=[2]),
        types.SimpleNamespace(devices=[5]),
    ]
    assert _pipeline_reused_devices(segments) == [5]


def test_pipeline_reused_devices_excludes_verifier_only_duplicate_peer():
    segments = [
        types.SimpleNamespace(
            kind="ep",
            devices=[0, 1],
            tp_options={
                "duplicate_peer": True,
                "reuse_peer_in_later_ls": True,
                "peer_devices": [1],
            },
        ),
        types.SimpleNamespace(kind="ls", devices=[1], tp_options={}),
    ]
    assert _pipeline_reused_devices(segments) == []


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


def test_compile_allows_epilog_on_nonlast_ls_segment():
    model = _mock_model(4)
    specs = [
        SegmentSpec("ls", "a", (0, 2), [0], None, True, {}),
        SegmentSpec("ls", "b", (2, 4), [1], None, None, {}),
    ]
    segs = compile_segments(model, specs)
    assert segs[0].owns_epilog is True
    assert segs[0].modules == model.modules[0:3] + model.modules[5:7]
    assert [e[2] for e in segs[0].fwd_modules] == [0, 1, 2]
    assert [e[2] for e in segs[0].epilog_fwd_modules] == [5, 6]
    assert segs[1].owns_epilog is False
    assert segs[1].modules == model.modules[3:5]


def test_compile_rejects_epilog_on_nonlast_tp_segment():
    model = _mock_model(4)
    specs = [
        SegmentSpec("tp", "a", (0, 2), [0, 1], 0, True, {}),
        SegmentSpec("ls", "b", (2, 4), [2], None, None, {}),
    ]
    with pytest.raises(ValueError, match="non-final epilog owner must be an ls"):
        compile_segments(model, specs)


def test_compile_rejects_multiple_epilog_owners():
    model = _mock_model(4)
    specs = [
        SegmentSpec("ls", "a", (0, 2), [0], None, True, {}),
        SegmentSpec("ls", "b", (2, 4), [1], None, True, {}),
    ]
    with pytest.raises(ValueError, match="exactly one segment"):
        compile_segments(model, specs)


def test_forward_runs_remote_epilog_after_tail_segment():
    calls = []
    front = types.SimpleNamespace(kind="ls", fwd_modules=["front"], epilog_fwd_modules=["epilog"])
    tail = types.SimpleNamespace(kind="ls", fwd_modules=["tail"], epilog_fwd_modules=[])
    model = types.SimpleNamespace(segments=[front, tail])
    model._transfer_to_ls_segment = lambda seg, x, env_var: x

    def forward_ls(x, params, fwd_modules):
        calls.append(fwd_modules[0])
        return x + 1

    model.forward_ls = forward_ls
    result = Model_SegmentedMixin.forward_segmented(model, torch.tensor(0), {})

    assert calls == ["front", "tail", "epilog"]
    assert result.item() == 3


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


def test_compile_allows_multiple_tp_segments():
    # Multiple TP segments are now supported: each TP output device becomes a real spawned worker so the main
    # process holds no process-group rank. With >= 2 TP segments every TP segment gets pseudo_output=False.
    model = _mock_model(4)
    specs = [
        SegmentSpec("tp", "front", (0, 1), [0, 1], 0, None, {}),
        SegmentSpec("tp", "mid", (1, 2), [2, 3], 2, None, {}),
        SegmentSpec("ls", "tail", (2, 4), [4], None, True, {}),
    ]
    segs = compile_segments(model, specs)
    assert len(segs) == 3
    assert segs[0].kind == "tp" and segs[0].pseudo_output is False
    assert segs[1].kind == "tp" and segs[1].pseudo_output is False
    assert segs[2].kind == "ls"


def test_compile_single_tp_segment_is_pseudo_output():
    # With exactly one TP segment the validated in-process pseudo-worker fast path is used.
    model = _mock_model(4)
    specs = [
        SegmentSpec("tp", "front", (0, 2), [0, 1], 0, None, {}),
        SegmentSpec("ls", "tail", (2, 4), [2], None, True, {}),
    ]
    segs = compile_segments(model, specs)
    assert segs[0].kind == "tp" and segs[0].pseudo_output is True
    assert segs[1].kind == "ls"


def test_tp_segment_keeps_fresh_returned_topk():
    stale = torch.tensor([[1, 2]], dtype=torch.int32)
    fresh = torch.tensor([[3, 4]], dtype=torch.int32)
    hidden = torch.zeros(1, 1, 4)
    seg = types.SimpleNamespace(
        tp_context=object(),
        last_kv_idx=0,
        modules=[],
    )
    model = types.SimpleNamespace()
    model._install_tp_context = lambda context: None

    def forward_tp(x, params, last_kv_idx, modules, return_hidden=False):
        params["_glm_dsa_topk"] = torch.tensor([[9, 9]], dtype=torch.int32)
        return hidden, fresh

    model.forward_tp = forward_tp
    params = {"_glm_dsa_topk": stale}

    result = Model_SegmentedMixin._forward_tp_segment(
        model, seg, hidden, params, return_hidden=True
    )

    assert result is hidden
    assert params["_glm_dsa_topk"] is fresh
    assert "_tp_return_glm_dsa_topk" not in params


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
