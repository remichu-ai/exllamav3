import pytest
import torch
import threading
import time
from types import SimpleNamespace
import weakref

from exllamav3.cache.cache import Cache
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.cache.host_page_store import HostPageStore
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.generator import Generator
from exllamav3.generator.job import Job
from exllamav3.generator.pagetable import (
    PageReservationError,
    PageTable,
    tensor_hash_checksum,
)
from exllamav3.model.model import Model


class _Attention:
    num_kv_heads = 1
    head_dim = 4
    cache_stores_v = False
    glm_indexer_wk = object()
    glm_indexer_head_dim = 3


class _Model:
    loaded_tp = False
    loaded_segmented = False
    loaded_hybrid = False
    config = SimpleNamespace(architecture="GlmMoeDsaForCausalLM")


class _Cache:
    def __init__(self, num_pages: int):
        self.max_num_tokens = num_pages * PAGE_SIZE
        self.model = _Model()
        self.host_page_stores = weakref.WeakSet()
        layer = CacheLayer_fp16(
            None,
            _Attention(),
            1,
            self.max_num_tokens,
            indexer_dim=3,
        )
        layer.alloc(torch.device("cpu"))
        self.layers = {(0, 0): layer}

    def page_schema(self):
        return {instance: layer.page_schema() for instance, layer in self.layers.items()}

    def page_size(self):
        return sum(
            tensor.num_bytes
            for schema in self.page_schema().values()
            for tensor in schema
        )


class _LayerSplitModel(_Model):
    loaded_tp = True
    loaded_segmented = True
    segments = (SimpleNamespace(kind="ls"), SimpleNamespace(kind="ls"))


class _LayerSplitCache(_Cache):
    def __init__(self, num_pages: int, devices: tuple[torch.device, ...]):
        self.max_num_tokens = num_pages * PAGE_SIZE
        self.model = _LayerSplitModel()
        self.host_page_stores = weakref.WeakSet()
        self.layers = {}
        for layer_idx, device in enumerate(devices):
            layer = CacheLayer_fp16(
                None,
                _Attention(),
                1,
                self.max_num_tokens,
                indexer_dim=3,
            )
            with torch.inference_mode():
                layer.alloc(device)
            self.layers[(layer_idx, 0)] = layer


class _Generator:
    enable_defrag = False
    model = None


def _chain(tokens: list[int]):
    result = []
    prev_hash = None
    for token in tokens:
        sequence = torch.full((1, PAGE_SIZE), token, dtype=torch.long)
        phash = tensor_hash_checksum(sequence, prev_hash)
        result.append((phash, prev_hash, sequence))
        prev_hash = phash
    return result


def _write_cache_page(cache: _Cache, page_index: int, value: int):
    for tensor_index, tensor in enumerate(cache.layers[(0, 0)].get_tensors()):
        tensor[page_index].fill_(value + tensor_index * 100)


def _expected_cache_page(cache: _Cache, page_index: int):
    layer = cache.layers[(0, 0)]
    return {
        spec.name: tensor[page_index].clone()
        for spec, tensor in zip(layer.page_schema(), layer.get_tensors())
    }


def _assert_cache_page(cache: _Cache, page_index: int, expected: dict):
    layer = cache.layers[(0, 0)]
    for spec, tensor in zip(layer.page_schema(), layer.get_tensors()):
        assert torch.equal(tensor[page_index], expected[spec.name])


def _allocate_complete(pagetable: PageTable, cache: _Cache, tokens: list[int]):
    chain = _chain(tokens)
    pages, _, _, _ = pagetable.allocate_pages(
        [phash for phash, _, _ in chain],
        0,
        None,
    )
    for value, page, (phash, prev_hash, sequence) in zip(tokens, pages, chain):
        _write_cache_page(cache, page.page_index, value)
        page.sequence.copy_(sequence)
        page.prev_hash = prev_hash
        page.kv_position = PAGE_SIZE
        page.update_hash(phash)
    pagetable.deallocate_pages(pages)
    return chain, pages


def _evict_hash(
    pagetable: PageTable,
    cache: _Cache,
    phash: bytes,
    replacement_start: int = 100,
):
    store = pagetable.host_page_store
    if store is not None:
        page = pagetable.unreferenced_pages.get(phash)
        if page is not None:
            assert store.spill_pages([page]) == 1
        store.set_spill_paused(True)
    replacement = replacement_start
    try:
        while phash in pagetable.unreferenced_pages:
            _allocate_complete(pagetable, cache, [replacement])
            replacement += 1
            assert replacement < replacement_start + pagetable.max_pages + 2
    finally:
        if store is not None:
            store.cancel_and_drain()
            store.set_spill_paused(False)


def _page_table_snapshot(pagetable: PageTable):
    return [
        (
            page.phash,
            page.prev_hash,
            page.ref_count,
            page.access_serial,
            page.kv_position,
            page.can_revert,
        )
        for page in pagetable.all_pages
    ]


def test_host_store_owns_payload_and_enforces_lru_capacity():
    cache = _Cache(2)
    pagetable = PageTable(_Generator(), cache)
    chain, pages = _allocate_complete(pagetable, cache, [11, 22])
    first_expected = _expected_cache_page(cache, pages[0].page_index)
    store = HostPageStore(cache, max_pages=1)

    assert store.spill_pages([pages[0]]) == 1
    _write_cache_page(cache, pages[0].page_index, 999)
    assert store.spill_pages([pages[1]]) == 1

    assert chain[0][0] not in store
    assert chain[1][0] in store
    assert store.snapshot()["pages_evicted"] == 1
    assert store.bytes_used == cache.page_size()
    assert not torch.equal(
        cache.layers[(0, 0)].k[pages[0].page_index],
        first_expected["k"],
    )


def test_generator_phase3_enable_forces_glm_indexer_sidecar():
    generator = object.__new__(Generator)
    generator.model = _Model()
    generator.cache = _Cache(2)
    generator.cache.model = generator.model
    generator.max_batch_size = 1
    generator.draft_model = None
    generator.pending_jobs = []
    generator.active_jobs = []
    generator.glm_paged_indexer_cache = False
    generator.glm_deferred_indexer_page_write = False
    generator.enable_defrag = False
    generator.pagetable = PageTable(generator, generator.cache)
    layer = generator.cache.layers[(0, 0)]
    layer.paged_indexer = False

    store = generator.enable_host_page_store(max_pages=2)

    assert generator.glm_paged_indexer_cache
    assert generator.glm_deferred_indexer_page_write
    assert layer.paged_indexer
    assert layer.indexer_k is not None
    assert any(spec.name == "indexer_k" for spec in layer.page_schema())
    assert generator.pagetable.host_page_store is store


def test_generator_phase6_disable_is_one_call_gpu_only_rollback():
    generator = object.__new__(Generator)
    generator.model = _Model()
    generator.cache = _Cache(2)
    generator.cache.model = generator.model
    generator.max_batch_size = 1
    generator.draft_model = None
    generator.pending_jobs = []
    generator.active_jobs = []
    generator.glm_paged_indexer_cache = False
    generator.glm_deferred_indexer_page_write = False
    generator.enable_defrag = False
    generator.pagetable = PageTable(generator, generator.cache)

    store = generator.enable_host_page_store(max_pages=2)
    closed_store = generator.disable_host_page_store()

    assert closed_store is store
    assert generator.pagetable.host_page_store is None
    assert not generator.glm_paged_indexer_cache
    assert not generator.glm_deferred_indexer_page_write
    assert store.snapshot()["closed"] is True
    assert store.snapshot()["pages"] == 0
    assert store.snapshot()["bytes_used"] == 0


def test_generator_phase6_disable_rejects_active_work():
    generator = object.__new__(Generator)
    generator.pending_jobs = [object()]
    generator.active_jobs = []

    with pytest.raises(RuntimeError, match="queue is empty"):
        generator.disable_host_page_store()


def test_completed_decode_page_preserves_chain_and_enters_host_store():
    cache = _Cache(4)
    generator = SimpleNamespace(
        pagetable=None,
        recurrent_checkpoint_interval=PAGE_SIZE,
        recurrent_cache=None,
        mtp_draft=False,
        max_total_tokens=cache.max_num_tokens,
        max_batch_size=1,
        padded_vocab_size=16,
        ngram_match_min=0,
        model=SimpleNamespace(caps={}),
        num_draft_tokens=0,
        draft_model=None,
        tokenizer=SimpleNamespace(
            get_id_to_piece_list=lambda _: [str(index) for index in range(16)],
        ),
    )
    pagetable = PageTable(generator, cache)
    generator.pagetable = pagetable
    store = HostPageStore(cache, max_pages=4, pin_memory=False)
    pagetable.set_host_page_store(store)
    input_ids = (torch.arange(PAGE_SIZE * 2) % 16).view(1, -1)
    job = Job(input_ids=input_ids, max_new_tokens=2)
    job.prepare_for_queue(generator, 1)
    job.allocate_pages()
    seq = job.sequences[0]
    first, completed = seq.allocated_pages[:2]

    first.sequence.copy_(input_ids[:, :PAGE_SIZE])
    first.prev_hash = None
    first.kv_position = PAGE_SIZE
    completed.sequence.copy_(input_ids[:, PAGE_SIZE:PAGE_SIZE * 2])
    completed.kv_position = PAGE_SIZE
    seq.kv_position = PAGE_SIZE * 2 - 1
    now = time.time()
    job.time_first_prefill = now
    job.time_first_token = now
    job.time_enqueued = 0.0
    job.time_prefill = 0.0
    job.time_generate = 0.0

    results = []
    job.receive_sample(None, torch.tensor([[1]]), None, None, None, results)

    expected = tensor_hash_checksum(input_ids[:, PAGE_SIZE:], first.phash)
    assert completed.phash == expected
    assert completed.prev_hash == first.phash

    job.deallocate_pages()
    assert store.wait_for_idle(timeout=2)
    assert expected in store, (
        store.snapshot(),
        completed.phash,
        completed.prev_hash,
        tensor_hash_checksum(completed.sequence, completed.prev_hash),
    )
    store.close()


def test_job_final_result_reports_ram_kv_restore():
    cache = _Cache(3)
    generator = SimpleNamespace(
        pagetable=None,
        recurrent_checkpoint_interval=PAGE_SIZE,
        recurrent_cache=None,
        mtp_draft=False,
        max_total_tokens=cache.max_num_tokens,
        max_batch_size=1,
        padded_vocab_size=16,
        ngram_match_min=0,
        model=SimpleNamespace(caps={}),
        num_draft_tokens=0,
        draft_model=None,
        tokenizer=SimpleNamespace(
            get_id_to_piece_list=lambda _: [str(index) for index in range(16)],
        ),
    )
    pagetable = PageTable(generator, cache)
    generator.pagetable = pagetable
    chain, _ = _allocate_complete(pagetable, cache, [11])
    store = HostPageStore(cache, max_pages=2, pin_memory=False)
    pagetable.set_host_page_store(store)
    _evict_hash(pagetable, cache, chain[0][0])

    input_ids = torch.full((1, PAGE_SIZE + 1), 11, dtype=torch.long)
    job = Job(input_ids=input_ids, max_new_tokens=2)
    job.prepare_for_queue(generator, 1)
    job.allocate_pages()
    now = time.time()
    job.time_first_prefill = now
    job.time_first_token = now
    job.time_enqueued = 0.0
    job.time_prefill = 0.0
    job.time_generate = 0.0

    results = []
    job.receive_sample(None, torch.tensor([[1]]), None, None, None, results)
    final = next(result for result in results if result["eos"])

    assert final["kv_ram_pages"] == 1
    assert final["kv_ram_tokens"] == PAGE_SIZE
    assert final["cached_pages"] == 1
    assert final["cached_tokens"] == PAGE_SIZE

    job.deallocate_pages()
    store.close()


def test_job_requeue_preserves_ram_kv_restore_count():
    job = Job(
        input_ids=torch.tensor([[1, 2]], dtype=torch.long),
        max_new_tokens=2,
        rq_state={"rq_new_tokens": 0, "kv_ram_pages": 3},
    )

    assert job.kv_ram_pages == 3


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_layer_split_fanout_round_trip_is_ready_on_every_device():
    devices = (torch.device("cuda:0"), torch.device("cuda:1"))
    cache = _LayerSplitCache(2, devices)
    generator = object.__new__(Generator)
    generator.model = cache.model
    generator.cache = cache
    generator.max_batch_size = 1
    generator.draft_model = None
    generator.pending_jobs = []
    generator.active_jobs = []
    generator.glm_paged_indexer_cache = False
    generator.glm_deferred_indexer_page_write = False
    generator.enable_defrag = False
    generator.pagetable = PageTable(generator, cache)
    store = generator.enable_host_page_store(
        max_pages=1,
        max_staging_pages=1,
    )
    store.set_spill_paused(True)
    with torch.inference_mode():
        chain, pages = _allocate_complete(generator.pagetable, cache, [11])
        for layer_idx, layer in cache.layers.items():
            for tensor_idx, tensor in enumerate(layer.get_tensors()):
                tensor[pages[0].page_index].fill_(1000 * (layer_idx[0] + 1) + tensor_idx)
    expected = {
        instance: {
            spec.name: tensor[pages[0].page_index].clone()
            for spec, tensor in zip(layer.page_schema(), layer.get_tensors())
        }
        for instance, layer in cache.layers.items()
    }

    store.set_spill_paused(False)
    assert store.spill_pages([pages[0]]) == 1
    with torch.inference_mode():
        for layer in cache.layers.values():
            for tensor in layer.get_tensors():
                tensor[1].zero_()

    phash = chain[0][0]
    assert store.acquire([phash])
    try:
        store.restore_pages([phash], [1])
    finally:
        store.release([phash])

    for instance, layer in cache.layers.items():
        for spec, tensor in zip(layer.page_schema(), layer.get_tensors()):
            assert torch.equal(tensor[1], expected[instance][spec.name])
    snapshot = store.snapshot()
    assert snapshot["devices"] == ("cuda:0", "cuda:1")
    assert set(snapshot["d2h_by_device"]) == {"cuda:0", "cuda:1"}
    assert set(snapshot["h2d_by_device"]) == {"cuda:0", "cuda:1"}
    assert sum(snapshot["page_bytes_by_device"].values()) == store.page_bytes
    assert snapshot["d2h_bytes"] == snapshot["h2d_bytes"] == store.page_bytes
    assert snapshot["pages_restored"] == 1
    store.close()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_layer_split_import_failure_waits_for_every_device(monkeypatch):
    cache = _LayerSplitCache(2, (torch.device("cuda:0"), torch.device("cuda:1")))
    pagetable = PageTable(_Generator(), cache)
    with torch.inference_mode():
        chain, pages = _allocate_complete(pagetable, cache, [11])
    store = HostPageStore(cache, max_pages=1, max_staging_pages=1)
    assert store.spill_pages([pages[0]]) == 1
    phash = chain[0][0]
    assert store.acquire([phash])

    slow_done = threading.Event()
    slow_layer = cache.layers[(1, 0)]
    original_slow_import = slow_layer.import_pages

    def fail_import(*_args, **_kwargs):
        raise RuntimeError("injected cuda:0 import failure")

    def slow_import(*args, **kwargs):
        time.sleep(0.05)
        original_slow_import(*args, **kwargs)
        slow_done.set()

    monkeypatch.setattr(cache.layers[(0, 0)], "import_pages", fail_import)
    monkeypatch.setattr(slow_layer, "import_pages", slow_import)
    try:
        with pytest.raises(RuntimeError, match="cache transfer failed on cuda:0.*injected"):
            store.restore_pages([phash], [1])
    finally:
        store.release([phash])

    assert slow_done.is_set()
    snapshot = store.snapshot()
    assert snapshot["import_failures"] == 1
    assert snapshot["h2d_transfer_batches"] == 0
    assert snapshot["pages_restored"] == 0
    store.close()


def test_true_tp_worker_cache_remains_rejected():
    cache = _Cache(1)
    cache.model = SimpleNamespace(
        loaded_tp=True,
        loaded_segmented=False,
        loaded_hybrid=False,
        config=_Model.config,
    )
    generator = object.__new__(Generator)
    generator.model = cache.model
    generator.cache = cache
    generator.max_batch_size = 1
    generator.draft_model = None
    generator.pending_jobs = []
    generator.active_jobs = []
    generator.enable_defrag = False
    generator.pagetable = PageTable(generator, cache)

    with pytest.raises(ValueError, match="not TP worker caches"):
        generator.enable_host_page_store(max_pages=1)


def test_model_restore_notification_forces_one_eager_forward():
    model = object.__new__(Model)
    model.modules = []
    model._restored_cache_pages = {}
    model._ls_graph_0 = {2048: object()}
    cache = SimpleNamespace()

    model.on_cache_pages_restored(id(cache), (5, 2), (0, PAGE_SIZE))

    assert not hasattr(model, "_ls_graph_0")
    params = {"cache": cache}
    cache_id = model._begin_restored_cache_forward(params)
    assert cache_id == id(cache)
    assert params["disable_decode_segment_graph"] is True
    assert params["_glm_host_pages_restored"]["physical_pages"] == (5, 2)

    model._finish_restored_cache_forward(cache_id)
    assert model._restored_cache_pages == {}


def test_prefill_pipeline_consumes_restore_on_first_chunk():
    model = object.__new__(Model)
    model.modules = []
    model._restored_cache_pages = {}
    model.prepare_inputs = lambda input_ids, params: input_ids
    observed = []

    def run_pipeline(chunk_inputs, chunk_params, mtp_capture=False):
        observed.append((chunk_inputs, chunk_params, mtp_capture))
        return "pipeline-result"

    model.prefill_segmented_pipeline = run_pipeline
    cache = SimpleNamespace()
    model.on_cache_pages_restored(id(cache), (5, 2), (0, PAGE_SIZE))
    chunk_input_ids = [torch.tensor([[1, 2]]), torch.tensor([[3]])]
    chunk_params = [{"cache": cache}, {"cache": cache}]

    result = model.prefill_pipeline(
        chunk_input_ids,
        chunk_params,
        mtp_capture=True,
    )

    assert result == "pipeline-result"
    assert observed[0][0] == chunk_input_ids
    assert observed[0][2] is True
    assert chunk_params[0]["disable_decode_segment_graph"] is True
    assert chunk_params[0]["_glm_host_pages_restored"]["physical_pages"] == (5, 2)
    assert "_glm_host_pages_restored" not in chunk_params[1]
    assert "disable_decode_segment_graph" not in chunk_params[1]
    assert model._restored_cache_pages == {}


def test_prefill_pipeline_clears_restore_after_failure():
    model = object.__new__(Model)
    model.modules = []
    model._restored_cache_pages = {}
    model.prepare_inputs = lambda input_ids, params: input_ids

    def fail_pipeline(*args, **kwargs):
        raise RuntimeError("injected pipeline failure")

    model.prefill_segmented_pipeline = fail_pipeline
    cache = SimpleNamespace()
    model.on_cache_pages_restored(id(cache), (5,), (0,))

    with pytest.raises(RuntimeError, match="injected pipeline failure"):
        model.prefill_pipeline([torch.tensor([[1]])], [{"cache": cache}])

    assert model._restored_cache_pages == {}


def test_interleaved_l2_then_l1_preflight_pins_later_gpu_pages():
    cache = _Cache(4)
    pagetable = PageTable(_Generator(), cache)
    chain, original_pages = _allocate_complete(pagetable, cache, [11, 22, 33])
    early_hash = chain[0][0]
    expected_early = _expected_cache_page(cache, original_pages[0].page_index)
    later_indices = [page.page_index for page in original_pages[1:]]
    store = HostPageStore(cache, max_pages=4)
    pagetable.set_host_page_store(store)
    restored = []
    pagetable.generator.model = SimpleNamespace(
        on_cache_pages_restored=lambda *args: restored.append(args)
    )
    _evict_hash(pagetable, cache, early_hash)

    assert early_hash in store
    assert all(chain[index][0] in pagetable.unreferenced_pages for index in (1, 2))
    pages, kv_position, cached_pages, _ = pagetable.allocate_pages(
        [phash for phash, _, _ in chain],
        1,
        None,
    )

    assert cached_pages == 3
    assert kv_position == 3 * PAGE_SIZE
    assert [page.page_index for page in pages[1:3]] == later_indices
    _assert_cache_page(cache, pages[0].page_index, expected_early)
    assert pagetable.last_host_admission | {
        "spill_wall_seconds": 0.0,
        "restore_wall_seconds": 0.0,
    } == {
        "preflight_l1_pages": 2,
        "preflight_l2_pages": 1,
        "preflight_cold_pages": 0,
        "l1_prefix_pages": 2,
        "l2_prefix_pages": 1,
        "reusable_prefix_pages": 3,
        "cold_prompt_pages": 0,
        "destination_pages": 2,
        "unique_pages": 1,
        "requested_suffix_output_pages": 1,
        "reserved_suffix_output_pages": 1,
        "reserved_destination_pages": 2,
        "reservation_failed": False,
        "restore_attempted": True,
        "restore_succeeded": True,
        "restore_error": None,
        "restored_pages": 1,
        "spilled_pages": 0,
        "spill_wall_seconds": 0.0,
        "spill_cancelled_pages": 0,
        "restore_wall_seconds": 0.0,
    }
    assert pagetable.last_host_admission["spill_wall_seconds"] >= 0
    assert pagetable.last_host_admission["restore_wall_seconds"] >= 0
    assert store.snapshot()["h2d_transfer_batches"] == 1
    assert store.snapshot()["pages_restored"] == 1
    assert restored == [
        (
            id(cache),
            tuple(page.page_index for page in pages[:3]),
            (0, PAGE_SIZE, PAGE_SIZE * 2),
        )
    ]
    pagetable.deallocate_pages(pages)


def test_pure_l1_prefix_activation_notifies_after_another_resident_request():
    cache = _Cache(4)
    pagetable = PageTable(_Generator(), cache)
    chain_a, _ = _allocate_complete(pagetable, cache, [11])
    chain_b, _ = _allocate_complete(pagetable, cache, [22])
    store = HostPageStore(cache, max_pages=4)
    store.set_spill_paused(True)
    pagetable.set_host_page_store(store)
    restored = []
    pagetable.generator.model = SimpleNamespace(
        on_cache_pages_restored=lambda *args: restored.append(args)
    )

    for phash in (chain_a[0][0], chain_b[0][0], chain_a[0][0]):
        pages, _, cached, _ = pagetable.allocate_pages([phash], 0, None)
        assert cached == 1
        pagetable.deallocate_pages(pages)

    assert [entry[2] for entry in restored] == [(0,), (0,), (0,)]
    assert restored[0][1] == restored[2][1]
    assert restored[0][1] != restored[1][1]
    store.close()


def test_one_page_short_reservation_starts_zero_transfer_and_mutates_nothing():
    cache = _Cache(3)
    pagetable = PageTable(_Generator(), cache)
    chain, _ = _allocate_complete(pagetable, cache, [11, 22, 33])
    early_hash = chain[0][0]
    store = HostPageStore(cache, max_pages=3)
    pagetable.set_host_page_store(store)
    _evict_hash(pagetable, cache, early_hash)
    before = _page_table_snapshot(pagetable)
    before_keys = list(store.records)

    with pytest.raises(PageReservationError, match="requires 4 unreferenced pages"):
        pagetable.allocate_pages(
            [phash for phash, _, _ in chain],
            1,
            None,
        )

    assert _page_table_snapshot(pagetable) == before
    assert list(store.records) == before_keys
    assert store.snapshot()["h2d_transfer_batches"] == 0
    assert pagetable.last_host_admission["reservation_failed"] is True
    assert not pagetable.referenced_pages


def test_host_capacity_eviction_turns_the_next_request_into_a_cold_miss():
    cache = _Cache(2)
    pagetable = PageTable(_Generator(), cache)
    chain, _ = _allocate_complete(pagetable, cache, [11])
    phash = chain[0][0]
    store = HostPageStore(cache, max_pages=1)
    pagetable.set_host_page_store(store)
    _evict_hash(pagetable, cache, phash)
    assert phash in store

    replacement = next(
        page
        for page in pagetable.unreferenced_pages.values()
        if page.kv_position == PAGE_SIZE and page.phash != phash
    )
    assert store.spill_pages([replacement]) == 1
    assert phash not in store
    transfers_before = store.snapshot()["h2d_transfer_batches"]

    pages, kv_position, cached_pages, _ = pagetable.allocate_pages([phash], 0, None)

    assert cached_pages == 0
    assert kv_position == 0
    assert pagetable.last_host_admission["l2_prefix_pages"] == 0
    assert pagetable.last_host_admission["cold_prompt_pages"] == 1
    assert store.snapshot()["h2d_transfer_batches"] == transfers_before
    pagetable.deallocate_pages(pages)


def test_two_requests_share_one_restored_prefix_with_independent_tails():
    cache = _Cache(6)
    pagetable = PageTable(_Generator(), cache)
    chain, _ = _allocate_complete(pagetable, cache, [11, 22, 33])
    early_hash = chain[0][0]
    store = HostPageStore(cache, max_pages=6)
    pagetable.set_host_page_store(store)
    _evict_hash(pagetable, cache, early_hash)

    first, _, first_cached, _ = pagetable.allocate_pages(
        [phash for phash, _, _ in chain],
        1,
        None,
    )
    second, _, second_cached, _ = pagetable.allocate_pages(
        [phash for phash, _, _ in chain],
        1,
        None,
    )

    assert first_cached == second_cached == 3
    assert [page.page_index for page in first[:3]] == [page.page_index for page in second[:3]]
    assert first[3].page_index != second[3].page_index
    assert all(page.ref_count == 2 for page in first[:3])
    assert store.snapshot()["pages_restored"] == 1
    pagetable.deallocate_pages(first)
    pagetable.deallocate_pages(second)


def test_import_failure_invalidates_destinations_and_recomputes_cold(monkeypatch):
    cache = _Cache(2)
    pagetable = PageTable(_Generator(), cache)
    chain, _ = _allocate_complete(pagetable, cache, [11])
    phash = chain[0][0]
    store = HostPageStore(cache, max_pages=2)
    pagetable.set_host_page_store(store)
    _evict_hash(pagetable, cache, phash)
    layer = cache.layers[(0, 0)]

    def fail_import(*_args, **_kwargs):
        raise RuntimeError("injected import failure")

    monkeypatch.setattr(layer, "import_pages", fail_import)
    pages, kv_position, cached_pages, _ = pagetable.allocate_pages([phash], 0, None)

    assert cached_pages == 0
    assert kv_position == 0
    assert pages[0].kv_position == 0
    assert phash not in store
    assert pagetable.last_host_admission["restore_attempted"] is True
    assert pagetable.last_host_admission["restore_succeeded"] is False
    assert store.snapshot()["import_failures"] == 1
    pagetable.deallocate_pages(pages)


def test_background_spill_does_not_block_release_and_protects_copying_page(monkeypatch):
    cache = _Cache(1)
    pagetable = PageTable(_Generator(), cache)
    chain, _ = _allocate_complete(pagetable, cache, [11])
    phash = chain[0][0]
    expected = _expected_cache_page(cache, 0)
    store = HostPageStore(cache, max_pages=1, max_staging_pages=1)
    pagetable.set_host_page_store(store)
    pages, _, _, _ = pagetable.allocate_pages([phash], 0, None)

    layer = cache.layers[(0, 0)]
    original_export = layer.export_pages
    copy_started = threading.Event()
    allow_copy = threading.Event()

    def delayed_export(*args, **kwargs):
        copy_started.set()
        assert allow_copy.wait(timeout=2)
        return original_export(*args, **kwargs)

    monkeypatch.setattr(layer, "export_pages", delayed_export)
    started = time.perf_counter()
    pagetable.deallocate_pages(pages)
    release_wall = time.perf_counter() - started

    assert release_wall < 0.05
    assert copy_started.wait(timeout=1)
    assert store.snapshot()["pending_pages"] == 1

    result = []
    reuse_thread = threading.Thread(
        target=lambda: result.append(store.prepare_gpu_reuse([pages[0]], 1)),
    )
    reuse_thread.start()
    time.sleep(0.02)
    assert reuse_thread.is_alive()
    allow_copy.set()
    reuse_thread.join(timeout=2)

    assert not reuse_thread.is_alive()
    assert result[0][0] == [pages[0]]
    assert result[0][2] >= 0.02
    assert phash in store
    for spec in layer.page_schema():
        stored = store.records[phash].payloads[(0, 0)].tensors[spec.name]
        assert torch.equal(stored[0], expected[spec.name])
        assert not stored.is_pinned()
    store.close()


def test_active_inference_gate_pauses_new_spill_batches():
    cache = _Cache(1)
    pagetable = PageTable(_Generator(), cache)
    chain, _ = _allocate_complete(pagetable, cache, [11])
    phash = chain[0][0]
    store = HostPageStore(cache, max_pages=1, max_staging_pages=1)
    active = threading.Event()
    active.set()
    store.set_activity_predicate(active.is_set)
    pagetable.set_host_page_store(store)

    pages, _, _, _ = pagetable.allocate_pages([phash], 0, None)
    pagetable.deallocate_pages(pages)
    assert not store.wait_for_idle(timeout=0.05)
    assert store.snapshot()["d2h_transfer_batches"] == 0

    active.clear()
    store.notify_activity_change()
    assert store.wait_for_idle(timeout=1)
    assert phash in store
    assert store.snapshot()["d2h_transfer_batches"] == 1
    store.close()


def test_l1_rereference_cancels_queued_spill_without_transfer():
    cache = _Cache(1)
    pagetable = PageTable(_Generator(), cache)
    chain, _ = _allocate_complete(pagetable, cache, [11])
    phash = chain[0][0]
    store = HostPageStore(cache, max_pages=1)
    store.set_spill_paused(True)
    pagetable.set_host_page_store(store)

    pages, _, _, _ = pagetable.allocate_pages([phash], 0, None)
    pagetable.deallocate_pages(pages)
    assert store.snapshot()["pending_pages"] == 1

    reused, _, cached, _ = pagetable.allocate_pages([phash], 0, None)
    assert cached == 1
    snapshot = store.snapshot()
    assert snapshot["pending_pages"] == 0
    assert snapshot["cancelled_transfers"] == 1
    assert snapshot["d2h_bytes"] == 0
    pagetable.deallocate_pages(reused)
    store.close()


def test_pageable_capacity_and_staging_are_strictly_bounded():
    cache = _Cache(3)
    pagetable = PageTable(_Generator(), cache)
    chain, _ = _allocate_complete(pagetable, cache, [11, 22, 33])
    store = HostPageStore(
        cache,
        max_pages=2,
        max_pending_pages=2,
        max_staging_pages=1,
        pin_memory=False,
    )
    store.set_spill_paused(True)
    pagetable.set_host_page_store(store)

    pages, _, _, _ = pagetable.allocate_pages(
        [phash for phash, _, _ in chain],
        0,
        None,
    )
    pagetable.deallocate_pages(pages)
    queued = store.snapshot()
    assert queued["pending_pages"] == 2
    assert queued["pages_skipped"] == 1
    assert queued["bytes_used"] == 0
    assert queued["bytes_reserved"] == 0

    store.set_spill_paused(False)
    assert store.wait_for_idle(timeout=1)
    finished = store.snapshot()
    assert finished["pages"] == 2
    assert finished["bytes_used"] == store.max_bytes
    assert finished["bytes_reserved"] == store.max_bytes
    assert finished["peak_staging_bytes"] <= cache.page_size()
    assert finished["peak_queue_depth"] == 2
    for record in store.records.values():
        for payload in record.payloads.values():
            assert all(not tensor.is_pinned() for tensor in payload.tensors.values())
    store.close()


def test_export_failure_publishes_nothing_and_releases_capacity(monkeypatch):
    cache = _Cache(1)
    pagetable = PageTable(_Generator(), cache)
    chain, _ = _allocate_complete(pagetable, cache, [11])
    phash = chain[0][0]
    store = HostPageStore(cache, max_pages=1)
    pagetable.set_host_page_store(store)
    layer = cache.layers[(0, 0)]

    def fail_export(*_args, **_kwargs):
        raise RuntimeError("injected D2H failure")

    monkeypatch.setattr(layer, "export_pages", fail_export)
    pages, _, _, _ = pagetable.allocate_pages([phash], 0, None)
    pagetable.deallocate_pages(pages)
    assert store.wait_for_idle(timeout=1)

    snapshot = store.snapshot()
    assert phash not in store
    assert snapshot["export_failures"] == 1
    assert snapshot["bytes_used"] == 0
    assert snapshot["bytes_reserved"] == 0
    assert pages[0].kv_position == PAGE_SIZE
    store.close()


def test_locked_record_survives_overlapping_admission():
    cache = _Cache(2)
    pagetable = PageTable(_Generator(), cache)
    chain, pages = _allocate_complete(pagetable, cache, [11, 22])
    first_hash, second_hash = chain[0][0], chain[1][0]
    store = HostPageStore(cache, max_pages=1, max_staging_pages=1)
    pagetable.set_host_page_store(store)
    assert store.spill_pages([pages[0]]) == 1
    assert store.acquire([first_hash])
    assert store.acquire([first_hash])

    second, _, _, _ = pagetable.allocate_pages([second_hash], 0, None)
    pagetable.deallocate_pages(second)
    assert store.wait_for_idle(timeout=1)
    assert first_hash in store
    assert second_hash not in store
    assert store.snapshot()["pages_skipped"] == 1

    store.release([first_hash])
    store.release([first_hash])
    assert store.records[first_hash].lock_count == 0
    store.close()


def test_close_cancels_queued_transfers_before_releasing_slabs():
    cache = _Cache(1)
    pagetable = PageTable(_Generator(), cache)
    chain, _ = _allocate_complete(pagetable, cache, [11])
    store = HostPageStore(cache, max_pages=1)
    store.set_spill_paused(True)
    pagetable.set_host_page_store(store)
    pages, _, _, _ = pagetable.allocate_pages([chain[0][0]], 0, None)
    pagetable.deallocate_pages(pages)
    assert store.snapshot()["pending_pages"] == 1

    store.close()

    snapshot = store.snapshot()
    assert snapshot["closed"] is True
    assert snapshot["pending_pages"] == 0
    assert snapshot["pages"] == 0
    assert snapshot["bytes_used"] == 0
    assert snapshot["cancelled_transfers"] == 1


def test_cache_close_hook_drains_registered_host_store():
    cache = _Cache(1)
    store = HostPageStore(cache, max_pages=1)

    assert store in cache.host_page_stores
    Cache.close_host_page_stores(cache)

    assert store.snapshot()["closed"] is True
    assert store not in cache.host_page_stores


def test_defrag_calls_transfer_interlock_before_page_rotation(monkeypatch):
    cache = _Cache(4)
    generator = _Generator()
    generator.enable_defrag = True
    pagetable = PageTable(generator, cache)
    store = HostPageStore(cache, max_pages=1)
    pagetable.set_host_page_store(store)
    pagetable.access_serial = pagetable.last_defrag_serial + pagetable.max_pages * 8
    drained = []
    original_drain = store.cancel_and_drain

    def observed_drain():
        drained.append(True)
        original_drain()

    monkeypatch.setattr(store, "cancel_and_drain", observed_drain)
    pagetable.defrag()

    assert drained == [True]
    store.close()


def test_wasted_spill_is_counted_once_when_gpu_l1_wins():
    cache = _Cache(1)
    pagetable = PageTable(_Generator(), cache)
    chain, pages = _allocate_complete(pagetable, cache, [11])
    phash = chain[0][0]
    store = HostPageStore(cache, max_pages=1)
    pagetable.set_host_page_store(store)
    assert store.spill_pages([pages[0]]) == 1

    for _ in range(2):
        reused, _, cached, _ = pagetable.allocate_pages([phash], 0, None)
        assert cached == 1
        pagetable.deallocate_pages(reused)

    assert store.snapshot()["wasted_spills"] == 1
    store.close()
