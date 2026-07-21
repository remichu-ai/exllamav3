import pytest
import torch

from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.cache.quant import CacheLayer_quant
from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.mla import MLA


class DummyAttention:
    num_kv_heads = 1
    head_dim = 4

    def __init__(self, cache_stores_v=True):
        self.cache_stores_v = cache_stores_v


def _fill_cache_tensors(cache):
    for tensor_idx, tensor in enumerate(cache.get_tensors()):
        values = torch.arange(tensor.numel(), dtype=torch.int64, device=tensor.device)
        values = ((values + tensor_idx * 17) % 113).reshape(tensor.shape).to(tensor.dtype)
        tensor.copy_(values)


def _expected_pages(cache, page_indices):
    return {
        spec.name: tensor.index_select(
            0, torch.tensor(page_indices, dtype=torch.long, device=tensor.device)
        ).cpu()
        for spec, tensor in zip(cache.page_schema(), cache.get_tensors())
    }


def _assert_pages(cache, page_indices, expected):
    for spec, tensor in zip(cache.page_schema(), cache.get_tensors()):
        actual = tensor.index_select(
            0, torch.tensor(page_indices, dtype=torch.long, device=tensor.device)
        ).cpu()
        assert torch.equal(actual, expected[spec.name])


def test_fp16_cache_allocates_k_and_v_by_default():
    cache = CacheLayer_fp16(None, DummyAttention(), 1, PAGE_SIZE)

    cache.alloc(torch.device("cpu"))

    assert cache.k is not None
    assert cache.v is not None
    assert cache.get_tensors() == [cache.k, cache.v]
    assert cache.storage_size() == 2 * cache.k.numel() * cache.k.element_size()


def test_fp16_cache_can_skip_dead_v_allocation():
    cache = CacheLayer_fp16(None, DummyAttention(cache_stores_v=False), 1, PAGE_SIZE)

    cache.alloc(torch.device("cpu"))

    assert cache.k is not None
    assert cache.v is None
    assert cache.get_kv(None, None) == (cache.k, None)
    assert cache.get_tensors() == [cache.k]
    assert cache.storage_size() == cache.k.numel() * cache.k.element_size()
    assert cache.tp_export(None)["args"]["store_v"] is False


def test_fp16_cache_copy_page_supports_k_only_cache():
    src = CacheLayer_fp16(None, DummyAttention(cache_stores_v=False), 1, PAGE_SIZE * 2)
    dst = CacheLayer_fp16(None, DummyAttention(cache_stores_v=False), 2, PAGE_SIZE * 2)
    src.alloc(torch.device("cpu"))
    dst.alloc(torch.device("cpu"))
    src.k[0, :3, 0, :] = torch.arange(12, dtype=torch.float16).view(3, 4)

    dst.copy_page(src, 0, 1, 3)

    assert torch.equal(dst.k[1, :3, 0, :], src.k[0, :3, 0, :])
    assert dst.v is None


def test_fp16_cache_copies_partial_glm_indexer_sidecar():
    src = CacheLayer_fp16(None, DummyAttention(cache_stores_v=False), 1, PAGE_SIZE * 2)
    dst = CacheLayer_fp16(None, DummyAttention(cache_stores_v=False), 2, PAGE_SIZE * 2)
    src.alloc(torch.device("cpu"))
    dst.alloc(torch.device("cpu"))
    src_idx = src.ensure_indexer(3)
    dst_idx = dst.ensure_indexer(3)
    src_idx[0] = torch.arange(PAGE_SIZE * 3, dtype=torch.float).view(PAGE_SIZE, 3)
    dst_idx.fill_(-1)

    dst.copy_page(src, 0, 1, 17)

    assert torch.equal(dst_idx[1, :17], src_idx[0, :17])
    assert torch.equal(dst_idx[1, 17], torch.full((3,), -1.0, dtype=torch.float))


def test_fp16_cache_preallocates_and_exports_paged_indexer():
    attention = DummyAttention(cache_stores_v=False)
    attention.glm_indexer_wk = object()
    attention.glm_indexer_head_dim = 3
    cache = CacheLayer_fp16(
        None,
        attention,
        1,
        PAGE_SIZE * 2,
        paged_indexer=True,
    )

    cache.alloc(torch.device("cpu"))

    assert cache.indexer_k.shape == (2, PAGE_SIZE, 3)
    assert cache.storage_size() == (
        cache.k.numel() * cache.k.element_size()
        + cache.indexer_k.numel() * cache.indexer_k.element_size()
    )
    exported = cache.tp_export(None)["args"]
    assert exported["paged_indexer"] is True
    assert exported["indexer_dim"] == 3

    schema = cache.page_schema()
    assert [tensor.name for tensor in schema] == ["k", "indexer_k"]
    assert sum(tensor.num_bytes for tensor in schema) == cache.storage_size() // 2


def test_fp16_page_schema_fails_if_a_canonical_tensor_is_omitted():
    cache = CacheLayer_fp16(None, DummyAttention(), 1, PAGE_SIZE)
    cache.alloc(torch.device("cpu"))
    original_get_tensors = cache.get_tensors
    extra = torch.empty(1, PAGE_SIZE, 1, dtype=torch.float16)
    cache.get_tensors = lambda: original_get_tensors() + [extra]

    with pytest.raises(AssertionError, match="every canonical cache tensor"):
        cache.page_schema()


def test_fp16_cache_round_trips_one_page_and_host_payload_owns_copy():
    cache = CacheLayer_fp16(
        None,
        DummyAttention(cache_stores_v=False),
        1,
        PAGE_SIZE * 3,
        indexer_dim=3,
    )
    cache.alloc(torch.device("cpu"))
    _fill_cache_tensors(cache)
    expected = _expected_pages(cache, [2])

    payload = cache.export_pages([2], pin_memory=False)
    for tensor in cache.get_tensors():
        tensor[2].zero_()
    cache.import_pages([0], payload)

    assert payload.page_count == 1
    assert payload.num_bytes == sum(spec.num_bytes for spec in cache.page_schema())
    _assert_pages(cache, [0], expected)


def test_fp16_host_payload_survives_cache_free_and_releases_storage():
    cache = CacheLayer_fp16(None, DummyAttention(), 1, PAGE_SIZE)
    cache.alloc(torch.device("cpu"))
    _fill_cache_tensors(cache)
    expected = _expected_pages(cache, [0])

    payload = cache.export_pages([0], pin_memory=False)
    cache.free()

    assert all(torch.equal(payload.tensors[name], value) for name, value in expected.items())
    payload.release()
    assert payload.tensors == {}
    assert payload.num_bytes == 0


def test_quant_cache_copies_and_exports_paged_indexer():
    attention = DummyAttention(cache_stores_v=True)
    attention.head_dim = 32
    attention.glm_indexer_wk = object()
    attention.glm_indexer_head_dim = 3
    src = CacheLayer_quant(
        None, attention, 1, PAGE_SIZE * 2, 4, 4, paged_indexer=True
    )
    dst = CacheLayer_quant(
        None, attention, 2, PAGE_SIZE * 2, 4, 4, paged_indexer=True
    )
    src.alloc(torch.device("cpu"))
    dst.alloc(torch.device("cpu"))
    src.indexer_k[0] = torch.arange(
        PAGE_SIZE * 3, dtype=torch.float
    ).view(PAGE_SIZE, 3)
    dst.indexer_k.fill_(-1)

    dst.copy_page(src, 0, 1, 17)

    assert torch.equal(dst.indexer_k[1, :17], src.indexer_k[0, :17])
    assert torch.equal(
        dst.indexer_k[1, 17], torch.full((3,), -1.0, dtype=torch.float)
    )
    assert dst.get_tensors()[-1] is dst.indexer_k
    assert dst.tp_export(None)["args"]["indexer_dim"] == 3


def test_quant_cache_can_store_compressed_mla_k_only():
    attention = DummyAttention(cache_stores_v=False)
    attention.head_dim = 576
    attention.cache_quantized_dim = 512
    cache = CacheLayer_quant(None, attention, 1, PAGE_SIZE, 8, 8)
    cache.alloc(torch.device("cpu"))

    assert cache.mla_fp8 is True
    assert cache.qv is None
    assert cache.qk.dtype == torch.uint8
    assert cache.qk.shape == (1, PAGE_SIZE, 656)
    assert cache.sv is None
    assert cache.sk is None
    assert cache.get_tensors() == [cache.qk]
    assert cache.storage_size() == cache.qk.numel() * cache.qk.element_size()
    assert cache.tp_export(None)["args"]["store_v"] is False


def test_quant_cache_can_select_all_gpu_mla_q8_backend():
    attention = DummyAttention(cache_stores_v=False)
    attention.head_dim = 576
    attention.cache_quantized_dim = 512
    cache = CacheLayer_quant(
        None, attention, 1, PAGE_SIZE, 8, 8, mla_backend="q8"
    )
    cache.alloc(torch.device("cpu"))

    assert cache.mla_fp8 is False
    assert cache.mla_q8 is True
    assert cache.qk.dtype == torch.int32
    assert cache.qk.shape == (1, PAGE_SIZE, 128)
    assert cache.sk.shape == (1, PAGE_SIZE, 16)
    assert cache.k_raw.shape == (1, PAGE_SIZE, 64)
    assert cache.qv is None
    assert cache.sv is None
    assert cache.storage_size() == PAGE_SIZE * 672
    assert cache.get_tensors() == [cache.qk, cache.k_raw, cache.sk]
    assert cache.tp_export(None)["args"]["mla_backend"] == "q8"
    schema = cache.page_schema()
    assert [tensor.name for tensor in schema] == ["qk", "k_raw", "sk"]
    assert sum(tensor.num_bytes for tensor in schema) == cache.storage_size()


def test_quant_mla_q8_cache_round_trips_noncontiguous_pages():
    attention = DummyAttention(cache_stores_v=False)
    attention.head_dim = 576
    attention.cache_quantized_dim = 512
    cache = CacheLayer_quant(
        None,
        attention,
        1,
        PAGE_SIZE * 4,
        8,
        8,
        mla_backend="q8",
        indexer_dim=3,
    )
    cache.alloc(torch.device("cpu"))
    _fill_cache_tensors(cache)
    expected = _expected_pages(cache, [0, 2])

    payload = cache.export_pages([0, 2], pin_memory=False)
    for tensor in cache.get_tensors():
        tensor[[0, 2]].zero_()
    cache.import_pages([1, 3], payload)

    assert [spec.name for spec in payload.schema] == ["qk", "k_raw", "sk", "indexer_k"]
    _assert_pages(cache, [1, 3], expected)


@pytest.mark.parametrize("cache_kind", ["fp16", "q8"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cache_page_round_trip_uses_pinned_host_payload_on_cuda(cache_kind):
    device = torch.device("cuda:0")
    attention = DummyAttention(cache_stores_v=False)
    if cache_kind == "fp16":
        cache = CacheLayer_fp16(
            None, attention, 1, PAGE_SIZE * 4, indexer_dim=3
        )
    else:
        attention.head_dim = 576
        attention.cache_quantized_dim = 512
        cache = CacheLayer_quant(
            None,
            attention,
            1,
            PAGE_SIZE * 4,
            8,
            8,
            mla_backend="q8",
            indexer_dim=3,
        )
    cache.alloc(device)
    _fill_cache_tensors(cache)
    expected = _expected_pages(cache, [0, 2])
    stream = torch.cuda.Stream(device=device)

    payload = cache.export_pages([0, 2], stream=stream)
    for tensor in cache.get_tensors():
        tensor[[0, 2]].zero_()
    cache.import_pages([1, 3], payload, stream=stream)

    assert all(tensor.is_pinned() for tensor in payload.tensors.values())
    _assert_pages(cache, [1, 3], expected)


def test_quant_cache_rejects_unknown_mla_backend():
    attention = DummyAttention(cache_stores_v=False)
    attention.head_dim = 576
    attention.cache_quantized_dim = 512

    with pytest.raises(ValueError, match="must be 'fp8' or 'q8'"):
        CacheLayer_quant(
            None, attention, 1, PAGE_SIZE, 8, 8,
            mla_backend="unknown",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_quant_mla_cache_keeps_fp16_on_pre_sm120_gpu():
    pre_sm120 = next(
        (
            torch.device(f"cuda:{idx}")
            for idx in range(torch.cuda.device_count())
            if torch.cuda.get_device_capability(idx)[0] < 12
        ),
        None,
    )
    if pre_sm120 is None:
        pytest.skip("No pre-SM120 CUDA device is visible")
    attention = DummyAttention(cache_stores_v=False)
    attention.head_dim = 576
    attention.cache_quantized_dim = 512
    cache = CacheLayer_quant(None, attention, 1, PAGE_SIZE, 8, 8)

    cache.alloc(pre_sm120)

    assert cache.mla_fp8_active is False
    assert cache.qk is None
    assert cache.k_fp16.dtype == torch.float16
    assert cache.get_kv(None, None) == (cache.k_fp16, None)


def test_mla_latent_mode_advertises_k_only_cache(monkeypatch):
    monkeypatch.setenv("GLM_MLA_MODE", "latent")

    mla = MLA(
        None,
        "model.layers.0.self_attn",
        0,
        hidden_size=6144,
        num_heads=64,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        q_lora_rank=2048,
        kv_lora_rank=512,
        rms_norm_eps=1e-6,
        rope_settings=None,
    )

    assert mla.cache_stores_v is False
    assert mla.num_kv_heads == 1
    assert mla.head_dim == 576
    assert mla.cache_quantized_dim == 512
