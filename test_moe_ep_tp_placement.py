"""Pure-Python tests for the moe_ep_tp (2D EP x TP) placement parser/validator.

No CUDA required. Exercises:
  - _normalize_placement_entries_2d / _validate_placement_entries_2d directly
  - apply_tp_placement_overrides with a fake allocator/plan
  - loading placement_ep3_tp2.yaml

Run:
    python test_moe_ep_tp_placement.py
"""

from types import SimpleNamespace

from exllamav3.model.model_tp_alloc import (
    TPAllocation,
    _normalize_placement_entries_2d,
    _validate_placement_entries_2d,
    apply_tp_placement_overrides,
    load_tp_placement_yaml,
)

NUM_EXPERTS = 128
INTERMEDIATE = 3072


def _valid_ep3_tp2():
    return [
        {"device": 0, "expert_first": 0,  "expert_last": 43,  "channel_first": 0,    "channel_last": 1536},
        {"device": 1, "expert_first": 0,  "expert_last": 43,  "channel_first": 1536, "channel_last": 3072},
        {"device": 2, "expert_first": 43, "expert_last": 86,  "channel_first": 0,    "channel_last": 1536},
        {"device": 3, "expert_first": 43, "expert_last": 86,  "channel_first": 1536, "channel_last": 3072},
        {"device": 4, "expert_first": 86, "expert_last": 128, "channel_first": 0,    "channel_last": 1536},
        {"device": 5, "expert_first": 86, "expert_last": 128, "channel_first": 1536, "channel_last": 3072},
    ]


def _norm(raw, num_devices=6, expected=None):
    return _normalize_placement_entries_2d("moe_ep_tp", raw, num_devices, expected)


def test_normalize_valid():
    entries = _norm(_valid_ep3_tp2())
    assert entries is not None
    assert len(entries) == 6
    assert entries[0] == (0, 0, 43, 0, 1536)
    assert entries[5] == (5, 86, 128, 1536, 3072)
    print("  ok: normalize valid EP3xTP2")


def test_normalize_missing_field():
    bad = [{"device": 0, "expert_first": 0, "expert_last": 128}]  # missing channel_*
    try:
        _norm(bad)
    except ValueError as e:
        assert "missing" in str(e).lower()
        print("  ok: normalize rejects missing fields")
        return
    raise AssertionError("expected ValueError for missing fields")


def test_normalize_dup_device():
    bad = [dict(e) for e in _valid_ep3_tp2()]
    bad[5] = dict(bad[0])  # duplicate device 0
    bad[5]["device"] = 0
    try:
        _norm(bad)
    except ValueError as e:
        assert "duplicate" in str(e).lower()
        print("  ok: normalize rejects duplicate device")
        return
    raise AssertionError("expected ValueError for duplicate device")


def test_normalize_wrong_device_set():
    # Only 5 devices specified for a 6-device plan
    bad = [e for e in _valid_ep3_tp2() if e["device"] != 5]
    try:
        _norm(bad, num_devices=6)
    except ValueError as e:
        assert "must specify every active plan device" in str(e)
        print("  ok: normalize rejects incomplete device set")
        return
    raise AssertionError("expected ValueError for incomplete device set")


def test_validate_valid():
    entries = _norm(_valid_ep3_tp2())
    _validate_placement_entries_2d("moe_ep_tp", entries, NUM_EXPERTS, INTERMEDIATE)
    print("  ok: validate accepts valid EP3xTP2")


def test_validate_expert_gap():
    entries = _norm(_valid_ep3_tp2())
    # Create a gap: shift the last group from 86..128 to 87..128
    entries = [
        (d, ef, el, cf, cl) if d < 4 else (d, ef + 1, el, cf, cl)
        for (d, ef, el, cf, cl) in entries
    ]
    try:
        _validate_placement_entries_2d("moe_ep_tp", entries, NUM_EXPERTS, INTERMEDIATE)
    except ValueError as e:
        assert "expert ranges must tile" in str(e)
        print("  ok: validate rejects expert gap")
        return
    raise AssertionError("expected ValueError for expert gap")


def test_validate_channel_overlap():
    entries = _norm(_valid_ep3_tp2())
    # Overlap channels within group [0,43): both devices claim [0, 1536)
    entries = [
        (d, ef, el, 0, 1536) if d in (0, 1) else (d, ef, el, cf, cl)
        for (d, ef, el, cf, cl) in entries
    ]
    try:
        _validate_placement_entries_2d("moe_ep_tp", entries, NUM_EXPERTS, INTERMEDIATE)
    except ValueError as e:
        assert "channels must tile" in str(e)
        print("  ok: validate rejects channel overlap")
        return
    raise AssertionError("expected ValueError for channel overlap")


def test_validate_misaligned_channel():
    entries = _norm(_valid_ep3_tp2())
    # Misalign a channel boundary (not a multiple of 128)
    entries = [
        (d, ef, el, cf + 1, cl) if d == 0 else (d, ef, el, cf, cl)
        for (d, ef, el, cf, cl) in entries
    ]
    try:
        _validate_placement_entries_2d("moe_ep_tp", entries, NUM_EXPERTS, INTERMEDIATE)
    except ValueError as e:
        assert "aligned" in str(e)
        print("  ok: validate rejects misaligned channel boundary")
        return
    raise AssertionError("expected ValueError for misaligned channel")


def test_validate_out_of_range_expert():
    bad = [
        {"device": i, "expert_first": 0, "expert_last": 200, "channel_first": 0, "channel_last": 3072}
        for i in range(6)
    ]
    entries = _norm(bad)
    try:
        _validate_placement_entries_2d("moe_ep_tp", entries, NUM_EXPERTS, INTERMEDIATE)
    except ValueError as e:
        assert "outside [0, 128]" in str(e)
        print("  ok: validate rejects out-of-range expert")
        return
    raise AssertionError("expected ValueError for out-of-range expert")


def test_validate_idle_device_ok():
    """An idle device (empty expert range) is allowed and excluded from coverage."""
    raw = [
        {"device": 0, "expert_first": 0,   "expert_last": 64,  "channel_first": 0,    "channel_last": 3072},
        {"device": 1, "expert_first": 64,  "expert_last": 128, "channel_first": 0,    "channel_last": 3072},
        {"device": 2, "expert_first": 0,   "expert_last": 0,   "channel_first": 0,    "channel_last": 0},
        {"device": 3, "expert_first": 0,   "expert_last": 0,   "channel_first": 0,    "channel_last": 0},
        {"device": 4, "expert_first": 0,   "expert_last": 0,   "channel_first": 0,    "channel_last": 0},
        {"device": 5, "expert_first": 0,   "expert_last": 0,   "channel_first": 0,    "channel_last": 0},
    ]
    entries = _norm(raw)
    _validate_placement_entries_2d("moe_ep_tp", entries, NUM_EXPERTS, INTERMEDIATE)
    print("  ok: validate accepts idle devices (empty expert range)")


def _fake_allocator(num_moe_layers=3):
    components = []
    for i in range(num_moe_layers):
        components.append(TPAllocation(
            key=f"model.layers.{i}.mlp",
            channel_width=1,
            channel_unit="experts",
            channels_to_split=NUM_EXPERTS,
            limit_key="moe",
            moe_num_experts=NUM_EXPERTS,
            moe_intermediate_size=INTERMEDIATE,
        ))
        components.append(TPAllocation(
            key=f"model.layers.{i}.shared_experts",
            channel_width=128,
            channel_unit="channels",
            channels_to_split=32,
            limit_key="mlp",
        ))
    return SimpleNamespace(components=components)


def _empty_plan(n=6):
    return [dict() for _ in range(n)]


def test_apply_writes_5tuples():
    allocator = _fake_allocator()
    plan = _empty_plan()
    plan = apply_tp_placement_overrides(allocator, plan, {"moe_ep_tp": _valid_ep3_tp2()})
    assert plan is not None
    for layer in range(3):
        key = f"model.layers.{layer}.mlp"
        for dev in range(6):
            entry = plan[dev][key]
            assert len(entry) == 5, f"expected 5-tuple at {key} dev {dev}, got {entry}"
            assert entry[4] == "experts_channels"
        # device 0: experts 0..43 channels 0..1536
        assert plan[0][key] == (0, 43, 0, 1536, "experts_channels")
        # device 5: experts 86..128 channels 1536..3072
        assert plan[5][key] == (86, 128, 1536, 3072, "experts_channels")
        # shared experts untouched
        assert f"model.layers.{layer}.shared_experts" not in plan[0]
    print("  ok: apply_tp_placement_overrides writes 5-tuples for all MoE layers")


def test_apply_does_not_touch_shared_experts():
    allocator = _fake_allocator()
    plan = _empty_plan()
    plan = apply_tp_placement_overrides(allocator, plan, {"moe_ep_tp": _valid_ep3_tp2()})
    for dev in range(6):
        for layer in range(3):
            assert f"model.layers.{layer}.shared_experts" not in plan[dev]
    print("  ok: moe_ep_tp does not touch shared experts (limit_key=mlp)")


def test_apply_yaml_file():
    allocator = _fake_allocator()
    plan = _empty_plan()
    plan = apply_tp_placement_overrides(allocator, plan, "placement_ep3_tp2.yaml")
    key = "model.layers.0.mlp"
    assert plan[0][key] == (0, 43, 0, 1536, "experts_channels")
    assert plan[5][key] == (86, 128, 1536, 3072, "experts_channels")
    print("  ok: apply from placement_ep3_tp2.yaml file")


def test_apply_mixed_1d_and_2d():
    """A YAML can carry both moe_ep_tp (2D) and a 1D selector such as attn: auto (no-op)."""
    allocator = _fake_allocator()
    plan = _empty_plan()
    plan = apply_tp_placement_overrides(allocator, plan, {
        "moe_ep_tp": _valid_ep3_tp2(),
        "attn": "auto",
    })
    assert plan[0]["model.layers.0.mlp"] == (0, 43, 0, 1536, "experts_channels")
    print("  ok: moe_ep_tp coexists with 1D auto selectors")


def test_apply_unmatched_selector():
    allocator = _fake_allocator()
    plan = _empty_plan()
    # A 1D-shaped selector that does not match any component key/limit_key.
    raw = [{"device": i, "first": 0, "last": 1} for i in range(6)]
    try:
        apply_tp_placement_overrides(allocator, plan, {"nonexistent_thing": raw})
    except ValueError as e:
        assert "did not match" in str(e).lower()
        print("  ok: unmatched selector raises")
        return
    raise AssertionError("expected ValueError for unmatched selector")


def main():
    tests = [
        test_normalize_valid,
        test_normalize_missing_field,
        test_normalize_dup_device,
        test_normalize_wrong_device_set,
        test_validate_valid,
        test_validate_expert_gap,
        test_validate_channel_overlap,
        test_validate_misaligned_channel,
        test_validate_out_of_range_expert,
        test_validate_idle_device_ok,
        test_apply_writes_5tuples,
        test_apply_does_not_touch_shared_experts,
        test_apply_yaml_file,
        test_apply_mixed_1d_and_2d,
        test_apply_unmatched_selector,
    ]
    failures = 0
    for t in tests:
        print(f"[run] {t.__name__}")
        try:
            t()
        except Exception as e:
            failures += 1
            print(f"  FAIL: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
