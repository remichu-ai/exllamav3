import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.pagetable import PageTable, tensor_hash_checksum


class _Cache:
    max_num_tokens = PAGE_SIZE


class _Generator:
    enable_defrag = False


def _page_hash(token: int) -> tuple[bytes, torch.Tensor]:
    sequence = torch.full((1, PAGE_SIZE), token, dtype=torch.long)
    return tensor_hash_checksum(sequence, None), sequence


def _complete_page(page, phash: bytes, sequence: torch.Tensor):
    page.sequence.copy_(sequence)
    page.prev_hash = None
    page.kv_position = PAGE_SIZE
    page.update_hash(phash)


def test_shadow_trace_detects_reuse_after_real_l1_eviction(monkeypatch):
    monkeypatch.setenv("EXL3_PAGED_CACHE_TRACE", "1")
    pagetable = PageTable(_Generator(), _Cache())
    events = []
    pagetable.trace.emit = events.append
    hash_a, seq_a = _page_hash(11)
    hash_b, seq_b = _page_hash(22)

    pages, _, _, _ = pagetable.allocate_pages([hash_a], 0, None, trace_request_id=1)
    _complete_page(pages[0], hash_a, seq_a)
    pagetable.deallocate_pages(pages)

    pages, _, _, _ = pagetable.allocate_pages([hash_b], 0, None, trace_request_id=2)
    _complete_page(pages[0], hash_b, seq_b)
    pagetable.deallocate_pages(pages)

    pages, _, _, _ = pagetable.allocate_pages([hash_a], 0, None, trace_request_id=3)
    admission = events[-1]
    completion = pagetable.trace.finish_request(3, PAGE_SIZE, 0, 1.25)

    assert admission["l1_prefix_pages"] == 0
    assert admission["hypothetical_l2_pages"] == 1
    assert admission["reusable_l1_l2_prefix_pages"] == 1
    assert admission["reuse_distance_admissions_min"] == 1
    assert completion["hypothetical_l2_avoided_prefill_seconds_exact"] == 1.25
    assert pagetable.trace.snapshot() == {
        "admissions": 3,
        "evictions": 2,
        "evictions_reverted": 0,
        "hypothetical_l2_hit_pages": 1,
        "distinct_page_hashes": 2,
        "shared_page_hash_requests": 1,
        "history_drops": 0,
    }
    pagetable.deallocate_pages(pages)


def test_unused_unique_page_cancels_provisional_eviction(monkeypatch):
    monkeypatch.setenv("EXL3_PAGED_CACHE_TRACE", "1")
    pagetable = PageTable(_Generator(), _Cache())
    pagetable.trace.emit = lambda _event: None
    phash, sequence = _page_hash(33)
    pages, _, _, _ = pagetable.allocate_pages([phash], 0, None, trace_request_id=1)
    _complete_page(pages[0], phash, sequence)
    pagetable.deallocate_pages(pages)

    unique, _, _, _ = pagetable.allocate_pages([], 1, None, trace_request_id=2)
    pagetable.deallocate_pages(unique)

    assert phash in pagetable.unreferenced_pages
    assert pagetable.trace.snapshot()["evictions"] == 0
    assert pagetable.trace.snapshot()["evictions_reverted"] == 1


def test_trace_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv("EXL3_PAGED_CACHE_TRACE", raising=False)

    pagetable = PageTable(_Generator(), _Cache())

    assert pagetable.trace is None


def test_trace_reset_discards_eviction_history(monkeypatch):
    monkeypatch.setenv("EXL3_PAGED_CACHE_TRACE", "1")
    pagetable = PageTable(_Generator(), _Cache())
    pagetable.trace.emit = lambda _event: None
    phash, sequence = _page_hash(44)
    pages, _, _, _ = pagetable.allocate_pages([phash], 0, None, trace_request_id=1)
    _complete_page(pages[0], phash, sequence)
    pagetable.deallocate_pages(pages)
    replacement, replacement_sequence = _page_hash(55)
    pages, _, _, _ = pagetable.allocate_pages(
        [replacement], 0, None, trace_request_id=2
    )
    _complete_page(pages[0], replacement, replacement_sequence)
    pagetable.deallocate_pages(pages)
    assert pagetable.trace.snapshot()["evictions"] == 1

    pagetable.reset_page_table()

    assert pagetable.trace.snapshot()["evictions"] == 0
    assert not pagetable.trace.evicted_pages
