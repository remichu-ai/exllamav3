import pytest
import torch

from exllamav3.cache.quant import CacheLayer_quant
from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.mla import MLA, _pack_mla_kv


class DummyMLAAttention:
    num_kv_heads = 1
    head_dim = 576
    cache_stores_v = False
    cache_quantized_dim = 512


class StopAfterQ8Write(Exception):
    pass


class RecordingQ8Cache:
    mla_q8 = True

    def __init__(self):
        self.block_table = None

    def update_mla_rows(
        self, cache_seqlens, block_table, rows, logical_start=None
    ):
        self.block_table = block_table
        raise StopAfterQ8Write


def _run_q8_write_until_cache(monkeypatch, params, *, prefill_graph, segment_graph):
    mla = object.__new__(MLA)
    mla.device = torch.device("cpu")
    mla._prefill_graph_active = prefill_graph
    mla._segment_graph_active = segment_graph
    mla._latent_graph_idx = torch.tensor([5], dtype=torch.long)
    mla._prefill_graph_cs = torch.tensor([5], dtype=torch.long)
    cache = RecordingQ8Cache()

    monkeypatch.setattr(mla, "_latent_contig_enabled", lambda: False)
    monkeypatch.setattr(mla, "_ensure_latent_graph_idx", lambda _device: None)
    monkeypatch.setattr(mla, "_ensure_prefill_graph_cs", lambda _device: None)
    monkeypatch.setattr(mla, "_get_cache_layer_from_params", lambda _params: cache)
    monkeypatch.setattr(
        mla,
        "_project_latent",
        lambda _x, _params: (
            None,
            None,
            torch.zeros(1, 1, 512, dtype=torch.float16),
            torch.zeros(1, 1, 64, dtype=torch.float16),
            None,
        ),
    )
    monkeypatch.setattr(
        mla,
        "_latent_rope",
        lambda _q_nope, _q_rope, k_rope, _params: (
            torch.zeros(1, 1, 1, 576, dtype=torch.float16),
            k_rope,
        ),
    )

    with pytest.raises(StopAfterQ8Write):
        mla._forward_cache_latent_impl(
            torch.zeros(1, 1, 1, dtype=torch.float16), 1, 1, params
        )
    return cache.block_table


def test_q8_segment_graph_write_uses_staged_block_table(monkeypatch):
    live = torch.tensor([[3, 2]], dtype=torch.int32)
    staged = torch.tensor([[1, 0]], dtype=torch.long)
    params = {
        "cache_seqlens": torch.tensor([5], dtype=torch.int32),
        "block_table": live,
        "_segment_graph_block_table_long": staged,
    }

    actual = _run_q8_write_until_cache(
        monkeypatch, params, prefill_graph=False, segment_graph=True
    )

    assert actual is staged


def test_q8_prefill_graph_write_uses_staged_block_table(monkeypatch):
    live = torch.tensor([[3, 2]], dtype=torch.int32)
    staged = torch.tensor([[1, 0]], dtype=torch.long)
    params = {
        "cache_seqlens": torch.tensor([5], dtype=torch.int32),
        "block_table": live,
        "_prefill_graph_block_table_long": staged,
    }

    actual = _run_q8_write_until_cache(
        monkeypatch, params, prefill_graph=True, segment_graph=False
    )

    assert actual is staged


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is unavailable",
)
def test_fp8_mla_cache_roundtrip_matches_reference_layout():
    sm120 = next(
        (
            torch.device(f"cuda:{idx}")
            for idx in range(torch.cuda.device_count())
            if torch.cuda.get_device_capability(idx)[0] >= 12
        ),
        None,
    )
    if sm120 is None:
        pytest.skip("No SM120 CUDA device is visible")
    cache = CacheLayer_quant(
        None, DummyMLAAttention(), 1, PAGE_SIZE * 2,
        k_bits=8, v_bits=8,
    )
    cache.alloc(sm120)
    block_table = torch.tensor([[1, 0]], dtype=torch.int32, device=sm120)
    cache_seqlens = torch.tensor([3], dtype=torch.int32, device=sm120)
    k, v = cache.get_kv(cache_seqlens, block_table)
    assert v is None

    torch.manual_seed(1)
    expected = torch.randn(2, 576, device=sm120, dtype=torch.float16)
    k[1, 3:5, 0, :].copy_(expected)
    cache.update_kv(cache_seqlens, block_table, k, None, 2)

    reference_packed = _pack_mla_kv(expected[:, :512], expected[:, 512:])
    assert torch.equal(cache.qk[1, 3:5], reference_packed)

    cache_seqlens.fill_(5)
    restored, _ = cache.get_kv(cache_seqlens, block_table)
    actual = restored[1, 3:5, 0, :]

    assert torch.equal(actual[:, 512:], expected[:, 512:].bfloat16().half())
    assert (actual[:, :512] - expected[:, :512]).abs().max().item() < 0.3
    assert (actual[:, :512] - expected[:, :512]).abs().mean().item() < 0.03


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is unavailable",
)
def test_q8_mla_cache_direct_paged_rows_roundtrip_on_all_architectures():
    device = torch.device("cuda:0")
    cache = CacheLayer_quant(
        None, DummyMLAAttention(), 1, PAGE_SIZE * 2,
        k_bits=8, v_bits=8, mla_backend="q8",
    )
    cache.alloc(device)
    block_table = torch.tensor([[1, 0]], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([PAGE_SIZE - 3], dtype=torch.int32, device=device)

    torch.manual_seed(2)
    expected = torch.randn(6, 576, device=device, dtype=torch.float16)
    cache.update_mla_rows(cache_seqlens, block_table, expected)

    positions = torch.tensor(
        [PAGE_SIZE + 2, PAGE_SIZE - 3, PAGE_SIZE, PAGE_SIZE - 1],
        device=device,
    )
    actual = cache.get_mla_rows(positions, block_table)
    expected_order = expected[[5, 0, 3, 2]]

    assert cache.mla_q8 is True
    assert cache.k_fp16 is None
    assert torch.equal(actual[:, 512:], expected_order[:, 512:])
    assert (actual[:, :512] - expected_order[:, :512]).abs().max().item() < 0.08
    assert (actual[:, :512] - expected_order[:, :512]).abs().mean().item() < 0.01

    prefix = cache.get_mla_prefix(PAGE_SIZE + 3, block_table)
    assert torch.equal(prefix[PAGE_SIZE - 3:PAGE_SIZE + 3, 512:], expected[:, 512:])
    assert (
        prefix[PAGE_SIZE - 3:PAGE_SIZE + 3, :512] - expected[:, :512]
    ).abs().mean().item() < 0.01


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is unavailable",
)
def test_q8_mla_cache_uses_quantized_storage_on_pre_sm120():
    device = next(
        (
            torch.device(f"cuda:{idx}")
            for idx in range(torch.cuda.device_count())
            if torch.cuda.get_device_capability(idx)[0] < 12
        ),
        None,
    )
    if device is None:
        pytest.skip("No pre-SM120 CUDA device is visible")

    cache = CacheLayer_quant(
        None, DummyMLAAttention(), 1, PAGE_SIZE,
        k_bits=8, v_bits=8, mla_backend="q8",
    )
    cache.alloc(device)

    assert cache.mla_q8 is True
    assert cache.qk is not None
    assert cache.sk is not None
    assert cache.k_raw is not None
    assert cache.k_fp16 is None


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is unavailable",
)
def test_q8_mla_cache_graph_replay_uses_staged_logical_start():
    device = torch.device("cuda:0")
    cache = CacheLayer_quant(
        None, DummyMLAAttention(), 1, PAGE_SIZE,
        k_bits=8, v_bits=8, mla_backend="q8",
    )
    cache.alloc(device)
    block_table = torch.tensor([[0]], dtype=torch.int32, device=device)
    captured_cache_seqlens = torch.tensor([1], dtype=torch.int32, device=device)
    staged_start = torch.tensor([3], dtype=torch.int64, device=device)
    static_rows = torch.randn(1, 576, dtype=torch.float16, device=device)

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        cache.update_mla_rows(
            captured_cache_seqlens, block_table, static_rows,
            logical_start=staged_start,
        )
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        cache.update_mla_rows(
            captured_cache_seqlens, block_table, static_rows,
            logical_start=staged_start,
        )

    replacement = torch.randn_like(static_rows)
    staged_start.fill_(7)
    static_rows.copy_(replacement)
    graph.replay()
    torch.cuda.synchronize(device)

    actual = cache.get_mla_rows(
        torch.tensor([7], dtype=torch.long, device=device), block_table
    )
    assert torch.equal(actual[:, 512:], replacement[:, 512:])
    assert (actual[:, :512] - replacement[:, :512]).abs().mean().item() < 0.01
