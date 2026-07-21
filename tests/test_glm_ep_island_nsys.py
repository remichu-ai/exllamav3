from GLM.analyze_ep_island_nsys import intersection_total, merge_intervals


def test_merge_intervals_coalesces_overlap_and_touching_ranges():
    assert merge_intervals([(5, 8), (1, 3), (3, 6), (10, 10)]) == [(1, 8)]


def test_intersection_total_counts_only_simultaneous_activity():
    owner = [(0, 5), (8, 12)]
    peer = [(2, 9), (11, 15)]
    assert intersection_total(owner, peer) == 5
