"""Unit tests for detect_moe_pairs() (per-pair NCCL process groups for MoE moe_ep_tp).

Pure-Python, no CUDA. Exercises apply_tp_placement_overrides() -> detect_moe_pairs().
"""
from types import SimpleNamespace

from exllamav3.model.model_tp_alloc import (
    TPAllocation,
    apply_tp_placement_overrides,
    detect_moe_pairs,
)

NUM_EXPERTS = 128
INTERMEDIATE = 3072


def _components():
    # One routed-MoE allocation and one unrelated attention allocation.
    return [
        SimpleNamespace(
            key="a.attn", limit_key="attn", channel_unit="channels", channel_width=1,
            channels_to_split=6144, moe_num_experts=None, moe_intermediate_size=None,
            current_split=[1, 1, 1, 1],
        ),
        SimpleNamespace(
            key="b.moe", limit_key="moe", channel_unit="channels", channel_width=1,
            channels_to_split=1, moe_num_experts=NUM_EXPERTS, moe_intermediate_size=INTERMEDIATE,
            current_split=[1, 1, 1, 1],
        ),
    ]


def _base_plan(num_devices=4):
    # Mimic compile_tp_plan() 3-tuple output for every device/component.
    plan = [{} for _ in range(num_devices)]
    for d in range(num_devices):
        plan[d]["a.attn"] = (0, 6144, "channels")
        plan[d]["b.moe"] = (0, INTERMEDIATE, "channels")
    return plan


def _paired_placement():
    # Mirrors runs/moe_paired_placement.yaml: dev0/dev1 hold experts 0..112, dev2/dev3 hold 112..128.
    return {"moe_ep_tp": [
        {"device": 0, "expert_first": 0,   "expert_last": 112, "channel_first": 0,    "channel_last": 1536},
        {"device": 1, "expert_first": 0,   "expert_last": 112, "channel_first": 1536, "channel_last": 3072},
        {"device": 2, "expert_first": 112, "expert_last": 128, "channel_first": 0,    "channel_last": 1536},
        {"device": 3, "expert_first": 112, "expert_last": 128, "channel_first": 1536, "channel_last": 3072},
    ]}


def test_detect_pairs_paired_placement():
    # active_devices with output device (0) last, exactly as _load_tp reorders them.
    active_devices = [1, 2, 3, 0]  # device -> rank: 1->0, 2->1, 3->2, 0->3
    allocator = SimpleNamespace(components=_components())
    plan = apply_tp_placement_overrides(allocator, _base_plan(), _paired_placement(), active_devices)

    groups = detect_moe_pairs(allocator, plan, active_devices)

    # Pair A = devices {0,1} -> global ranks {3,0} = sorted (0,3)
    # Pair B = devices {2,3} -> global ranks {1,2} = sorted (1,2)
    assert groups is not None, "expected pair groups for moe_ep_tp placement"
    assert set(groups.keys()) == {(0, 3), (1, 2)}, f"unexpected pair keys: {set(groups.keys())}"
    assert set(groups[(0, 3)]) == {0, 1}, groups[(0, 3)]
    assert set(groups[(1, 2)]) == {2, 3}, groups[(1, 2)]

    # Plan entries augmented to 6-tuples whose 6th element is the pair ranks.
    for d in (0, 1):
        entry = plan[d]["b.moe"]
        assert len(entry) == 6, f"dev {d}: expected 6-tuple, got {entry}"
        assert entry[5] == (0, 3), f"dev {d}: wrong pair ranks {entry[5]}"
    for d in (2, 3):
        entry = plan[d]["b.moe"]
        assert len(entry) == 6, f"dev {d}: expected 6-tuple, got {entry}"
        assert entry[5] == (1, 2), f"dev {d}: wrong pair ranks {entry[5]}"

    # Non-moe components untouched (still 3-tuples).
    for d in range(4):
        assert plan[d]["a.attn"] == (0, 6144, "channels"), plan[d]["a.attn"]
    print("PASS test_detect_pairs_paired_placement")


def test_detect_pairs_flat_returns_none():
    # No moe_ep_tp placement override -> MoE entries stay 3-tuples -> detect returns None.
    active_devices = [1, 2, 3, 0]
    allocator = SimpleNamespace(components=_components())
    plan = _base_plan()  # no override applied
    groups = detect_moe_pairs(allocator, plan, active_devices)
    assert groups is None, f"expected None for flat plan, got {groups}"
    # Entries must remain 3-tuples (no augmentation).
    for d in range(4):
        assert plan[d]["b.moe"] == (0, INTERMEDIATE, "channels"), plan[d]["b.moe"]
    print("PASS test_detect_pairs_flat_returns_none")


def test_detect_pairs_single_device_range_not_augmented():
    # A placement where one expert range lives on a single device must not create a pair.
    active_devices = [0, 1, 2]
    placement = {"moe_ep_tp": [
        {"device": 0, "expert_first": 0,   "expert_last": 64,  "channel_first": 0, "channel_last": 1536},
        {"device": 1, "expert_first": 0,   "expert_last": 64,  "channel_first": 1536, "channel_last": 3072},
        {"device": 2, "expert_first": 64,  "expert_last": 128, "channel_first": 0, "channel_last": 3072},
    ]}
    allocator = SimpleNamespace(components=[
        SimpleNamespace(
            key="b.moe", limit_key="moe", channel_unit="channels", channel_width=1,
            channels_to_split=1, moe_num_experts=NUM_EXPERTS, moe_intermediate_size=INTERMEDIATE,
            current_split=[1, 1, 1],
        ),
    ])
    plan = apply_tp_placement_overrides(allocator, _base_plan(3), placement, active_devices)
    groups = detect_moe_pairs(allocator, plan, active_devices)
    # Only {0,1} form a pair (rank tuple (0,1)); device 2 is alone -> no group, entry stays 5-tuple.
    assert set(groups.keys()) == {(0, 1)}, groups
    assert len(plan[2]["b.moe"]) == 5, plan[2]["b.moe"]
    assert len(plan[0]["b.moe"]) == 6 and plan[0]["b.moe"][5] == (0, 1)
    assert len(plan[1]["b.moe"]) == 6 and plan[1]["b.moe"][5] == (0, 1)
    print("PASS test_detect_pairs_single_device_range_not_augmented")


if __name__ == "__main__":
    test_detect_pairs_paired_placement()
    test_detect_pairs_flat_returns_none()
    test_detect_pairs_single_device_range_not_augmented()
    print("All tests passed.")
