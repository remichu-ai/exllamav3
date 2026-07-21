import types

import pytest
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.model.model_ls import Model_LSMixin
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
from exllamav3.modules import mla as mla_module
from exllamav3.modules.mla import MLA
from exllamav3.modules.transformer import TransformerBlock


def _bare_mla():
    module = object.__new__(MLA)
    module.device = torch.device("cpu")
    module._decode_graph_T = None
    module._latent_graph_idx = None
    module._latent_contig_cache = None
    module._glm_idx_kcache = None
    module._glm_idx_kcache_len = 0
    module._glm_idx_workspace_mode = None
    module._glm_idx_slab_rows = 0
    module._glm_idx_slab_capacity = 0
    module._glm_idx_slab_owners = None
    module._glm_idx_slab_lens = None
    module._idx_score_tdev = None
    module._idx_score_out = None
    module._idx_score_graph = None
    module._idx_static_pos = None
    module._b12x_cache = None
    module._b12x_static_q = None
    module._b12x_static_active = None
    module._segment_graph_active = False
    module._segment_graph_state_T = None
    module._segment_graph_state_cs = None
    module._segment_graph_state_active = None
    module._segment_graph_coalesced_T_all = None
    module._segment_graph_coalesced_cs_all = None
    module._segment_graph_coalesced_active_all = None
    module._segment_graph_coalesced_topk_all = None
    module._segment_graph_coalesced_topks = None
    module._segment_graph_coalesced_views = None
    module._segment_graph_batch_T_all = None
    module._segment_graph_batch_cs_all = None
    module._segment_graph_batch_active_all = None
    module._segment_graph_batch_topk_all = None
    module._segment_graph_batch_shape = None
    module._segment_graph_batch_views = None
    module._segment_graph_batch_row_views = None
    module._prefill_graph_active = False
    module.glm_indexer_present = False
    module.glm_indexer_topk = 0
    return module


def test_env_flag_supports_default_on_with_explicit_rollback(monkeypatch):
    monkeypatch.delenv("GLM_MTP_TV_BMM_ATTN", raising=False)
    assert mla_module._env_flag("GLM_MTP_TV_BMM_ATTN", default=True)

    monkeypatch.setenv("GLM_MTP_TV_BMM_ATTN", "0")
    assert not mla_module._env_flag("GLM_MTP_TV_BMM_ATTN", default=True)


def test_concurrent_batched_mla_follows_profile_with_explicit_rollback(monkeypatch):
    monkeypatch.delenv("GLM_CONCURRENT_DECODE_SEGMENT_GRAPH", raising=False)
    monkeypatch.delenv("GLM_CONCURRENT_BATCHED_MLA", raising=False)
    assert not mla_module._glm_concurrent_batched_mla_enabled()

    monkeypatch.setenv("GLM_CONCURRENT_DECODE_SEGMENT_GRAPH", "1")
    assert mla_module._glm_concurrent_batched_mla_enabled()

    monkeypatch.setenv("GLM_CONCURRENT_BATCHED_MLA", "0")
    assert not mla_module._glm_concurrent_batched_mla_enabled()


def test_mtp_tv_fused_score_rows_defaults_on_with_explicit_rollback(monkeypatch):
    monkeypatch.delenv("GLM_MTP_TV_INDEXER_FUSED_SCORE_ROWS", raising=False)
    assert mla_module._glm_mtp_tv_fused_score_rows_enabled()

    monkeypatch.setenv("GLM_MTP_TV_INDEXER_FUSED_SCORE_ROWS", "0")
    assert not mla_module._glm_mtp_tv_fused_score_rows_enabled()


def test_mtp_tv_score_kernel_defaults_on_only_for_validated_s_rows(monkeypatch):
    monkeypatch.delenv("GLM_MTP_TV_INDEXER_SCORE_KERNEL", raising=False)
    assert mla_module._glm_mtp_tv_indexer_score_kernel_enabled(2)
    assert mla_module._glm_mtp_tv_indexer_score_kernel_enabled(5)
    assert mla_module._glm_mtp_tv_indexer_score_kernel_enabled(6)
    assert mla_module._glm_mtp_tv_indexer_score_kernel_enabled(10)
    assert not mla_module._glm_mtp_tv_indexer_score_kernel_enabled(1)
    assert not mla_module._glm_mtp_tv_indexer_score_kernel_enabled(11)

    monkeypatch.setenv("GLM_MTP_TV_INDEXER_SCORE_KERNEL", "0")
    assert not mla_module._glm_mtp_tv_indexer_score_kernel_enabled(4)


@pytest.mark.parametrize(
    ("seqlen", "expected"),
    [
        (5, ()),
        (6, ((0, 3), (3, 6))),
        (8, ((0, 4), (4, 8))),
        (10, ((0, 5), (5, 10))),
        (11, ()),
    ],
)
def test_mtp_tv_fused_score_row_chunks_are_balanced(seqlen, expected):
    assert mla_module._glm_mtp_tv_fused_score_row_chunks(seqlen) == expected


def test_sparse_segment_state_is_staged_without_dense_decode_flag(monkeypatch):
    monkeypatch.delenv("GLM_MLA_DECODE_GRAPH", raising=False)
    monkeypatch.delenv("GLM_DECODE_SEGMENT_STATE_SHARED", raising=False)
    monkeypatch.setenv("GLM_DSA_SPARSE", "0")
    attn = _bare_mla()
    attn._glm_idx_kcache = torch.zeros(64, 4)
    block = types.SimpleNamespace(attn=attn)

    bucket = Model_LSMixin._decode_graph_set_per_token(
        [(block, 0, 0)],
        {"cache_seqlens": torch.tensor([17], dtype=torch.int32)},
        torch.device("cpu"),
    )

    assert bucket == 2048
    assert attn._segment_graph_active
    assert attn._decode_graph_T.item() == 18
    assert attn._latent_graph_idx.item() == 17
    assert attn._glm_idx_kcache_len == 18
    assert attn._idx_score_tdev.item() == 18


def test_s4_segment_state_stages_base_and_live_lengths(monkeypatch):
    monkeypatch.setenv("GLM_DSA_SPARSE", "0")
    monkeypatch.delenv("GLM_DECODE_SEGMENT_STATE_SHARED", raising=False)
    monkeypatch.delenv("GLM_DECODE_SEGMENT_STATE_COALESCED", raising=False)
    attn = _bare_mla()
    attn.glm_indexer_topk = 2048
    attn._glm_idx_kcache = torch.zeros(8192, 4)
    block = types.SimpleNamespace(attn=attn)

    bucket = Model_LSMixin._decode_graph_set_per_token(
        [(block, 0, 0)],
        {"cache_seqlens": torch.tensor([4094], dtype=torch.int32)},
        torch.device("cpu"),
        rows=4,
    )

    assert bucket == 8192
    assert attn._segment_graph_active
    assert attn._decode_graph_T.item() == 4098
    assert attn._latent_graph_idx.item() == 4094
    assert attn._idx_score_tdev.item() == 4098


def test_s4_segment_graph_key_includes_verifier_policy(monkeypatch):
    monkeypatch.setenv("GLM_MTP_TV_EXTEND", "1")
    monkeypatch.setenv("GLM_MTP_TV_INDEXER_FULL_SCORE", "1")
    monkeypatch.setenv("GLM_MTP_TV_INDEXER_SCORE_KERNEL", "1")
    first = Model_LSMixin._decode_graph_cache_key(4, 8192)

    monkeypatch.setenv("GLM_MTP_TV_INDEXER_SCORE_KERNEL", "0")
    second = Model_LSMixin._decode_graph_cache_key(4, 8192)

    assert Model_LSMixin._decode_graph_cache_key(1, 8192) == 8192
    assert first != second


def test_concurrent_segment_graph_key_includes_batch_and_row_buckets():
    first = Model_LSMixin._decode_graph_cache_key(2, (2048, 4096))
    second = Model_LSMixin._decode_graph_cache_key(2, (4096, 4096))
    b4 = Model_LSMixin._decode_graph_cache_key(4, (2048,) * 4)

    assert Model_LSMixin._decode_graph_cache_key(1, 4096) == 4096
    assert first != second
    assert first != b4


def test_concurrent_segment_graph_state_is_owned_by_compact_request_order():
    graph_state = {
        "cache_ptrs": (11, 12),
        "state_mode": "batch",
        "sequence_ids": (101, 102),
        "transition_epoch": 7,
    }

    assert Model_LSMixin._decode_graph_state_matches(
        graph_state, (11, 12), "batch", (101, 102)
    )
    assert not Model_LSMixin._decode_graph_state_matches(
        graph_state, (11, 12), "batch", (201, 202)
    )
    assert Model_LSMixin._decode_graph_state_matches(
        graph_state, (11, 12), "batch"
    )
    assert Model_LSMixin._decode_graph_state_matches(
        graph_state, (11, 12), "batch", (101, 102), 7
    )
    assert not Model_LSMixin._decode_graph_state_matches(
        graph_state, (11, 12), "batch", (101, 102), 8
    )


def test_concurrent_segment_graph_route_is_explicit_and_b1_safe(monkeypatch):
    monkeypatch.setenv("GLM_DECODE_SEGMENT_GRAPH", "1")
    monkeypatch.setenv("GLM_CONCURRENT_DECODE_SEGMENT_GRAPH", "1")
    marker = torch.ones(2, 1, 1)
    modules = []
    harness = types.SimpleNamespace(
        fwd_modules=modules,
        should_profile_minimax_m3_decode=lambda _params, _x: False,
        _forward_ls_graphed=lambda _x, _params, _modules: marker,
        _capture_glm_idx_topk_oracle=lambda *_args: None,
    )
    x = torch.zeros(2, 1, 1)

    eager = Model_LSMixin.forward_ls(harness, x, {}, modules)
    graphed = Model_LSMixin.forward_ls(
        harness, x, {"glm_concurrent_segment_graph": True}, modules
    )

    assert eager is x
    assert graphed is marker


def test_s4_full_segment_route_selects_promoted_graph_entry(monkeypatch):
    monkeypatch.setenv("GLM_MTP_FULL_SEGMENT_VERIFY_GRAPH", "1")
    monkeypatch.setenv("GLM_MTP_TV_GRAPH", "0")
    marker = torch.ones(1, 4, 1)
    harness = types.SimpleNamespace(
        fwd_modules=[],
        _forward_ls_graphed=lambda _x, _params, _modules: marker,
    )

    result = Model_LSMixin.forward_ls(
        harness,
        torch.zeros(1, 4, 1),
        {"glm_forward_mode": "target_verify"},
        [],
    )

    assert result is marker


def test_grouped_s4_moe_capture_requires_explicit_gate(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.delenv("GLM_MTP_VERIFY_MOE_BATCH_CAPTURE", raising=False)
    assert not BlockSparseMLP._use_mtp_verify_moe_batch_capture()

    monkeypatch.setenv("GLM_MTP_VERIFY_MOE_BATCH_CAPTURE", "1")
    assert BlockSparseMLP._use_mtp_verify_moe_batch_capture()


def test_decode_graph_latent_keeps_new_rows_addressable_within_bucket():
    attn = _bare_mla()
    attn._latent_contig_cache = torch.arange(20, dtype=torch.float16).view(10, 2)

    capture_view, bucket = attn._decode_graph_latent(
        attn._latent_contig_cache[:7], 7
    )

    assert bucket == 10
    assert capture_view.shape == (10, 2)
    assert torch.equal(capture_view[7], attn._latent_contig_cache[7])


def test_segment_graph_layers_share_one_staged_scalar_set(monkeypatch):
    monkeypatch.setenv("GLM_DSA_SPARSE", "0")
    monkeypatch.setenv("GLM_DECODE_SEGMENT_STATE_SHARED", "1")
    first = _bare_mla()
    second = _bare_mla()
    first._glm_idx_kcache = torch.zeros(64, 4)
    second._glm_idx_kcache = torch.zeros(64, 4)

    bucket = Model_LSMixin._decode_graph_set_per_token(
        [
            (types.SimpleNamespace(attn=first), 0, 0),
            (types.SimpleNamespace(attn=second), 0, 1),
        ],
        {"cache_seqlens": torch.tensor([23], dtype=torch.int32)},
        torch.device("cpu"),
    )

    assert bucket == 2048
    assert first._decode_graph_T is second._decode_graph_T
    assert first._latent_graph_idx is second._latent_graph_idx
    assert first._idx_score_tdev is second._idx_score_tdev
    assert first._decode_graph_T.item() == 24
    assert first._latent_graph_idx.item() == 23


def test_segment_graph_shared_state_is_opt_in(monkeypatch):
    monkeypatch.setenv("GLM_DSA_SPARSE", "0")
    monkeypatch.delenv("GLM_DECODE_SEGMENT_STATE_SHARED", raising=False)
    first = _bare_mla()
    second = _bare_mla()

    Model_LSMixin._decode_graph_set_per_token(
        [
            (types.SimpleNamespace(attn=first), 0, 0),
            (types.SimpleNamespace(attn=second), 0, 1),
        ],
        {"cache_seqlens": torch.tensor([31], dtype=torch.int32)},
        torch.device("cpu"),
    )

    assert first._decode_graph_T is not second._decode_graph_T
    assert first._latent_graph_idx is not second._latent_graph_idx
    assert first._decode_graph_T.item() == second._decode_graph_T.item() == 32
    assert first._latent_graph_idx.item() == second._latent_graph_idx.item() == 31


def test_segment_graph_coalesced_state_keeps_private_stable_slices(monkeypatch):
    monkeypatch.setenv("GLM_DSA_SPARSE", "0")
    monkeypatch.delenv("GLM_DECODE_SEGMENT_STATE_SHARED", raising=False)
    monkeypatch.setenv("GLM_DECODE_SEGMENT_STATE_COALESCED", "1")
    first = _bare_mla()
    second = _bare_mla()
    first.glm_indexer_topk = 5
    second.glm_indexer_topk = 9
    for attn in (first, second):
        attn._glm_idx_kcache = torch.zeros(64, 4)
        attn._idx_static_pos = torch.zeros(1, dtype=torch.long)
        attn._b12x_cache = torch.zeros(64, 1, 4, dtype=torch.uint8)
        attn._b12x_static_q = torch.empty(0)
        attn._b12x_static_active = torch.zeros(1, dtype=torch.int32)
        attn._b12x_sparse_decode = lambda: True

    tb_slice = [
        (types.SimpleNamespace(attn=first), 0, 0),
        (types.SimpleNamespace(attn=second), 0, 1),
    ]
    Model_LSMixin._decode_graph_set_per_token(
        tb_slice,
        {"cache_seqlens": torch.tensor([6], dtype=torch.int32)},
        torch.device("cpu"),
    )

    assert first._decode_graph_T.data_ptr() != second._decode_graph_T.data_ptr()
    assert first._latent_graph_idx.data_ptr() != second._latent_graph_idx.data_ptr()
    assert first._idx_score_tdev is first._decode_graph_T
    assert second._idx_score_tdev is second._decode_graph_T
    # _idx_static_pos must stay module-private (never aliased to the
    # generator-owned cs scalar): the prefix graph reads cs via a recorded
    # copy, so replacing the outer graph cannot dangle the prefix statics.
    assert first._idx_static_pos is not first._latent_graph_idx
    assert second._idx_static_pos is not second._latent_graph_idx
    assert first._idx_static_pos.data_ptr() != first._latent_graph_idx.data_ptr()
    assert second._idx_static_pos.data_ptr() != second._latent_graph_idx.data_ptr()
    assert first._b12x_static_active is first._segment_graph_state_active
    assert second._b12x_static_active is second._segment_graph_state_active
    assert first._decode_graph_T.item() == second._decode_graph_T.item() == 7
    assert first._latent_graph_idx.item() == second._latent_graph_idx.item() == 6
    assert first._b12x_static_active.item() == 5
    assert second._b12x_static_active.item() == 7

    backing_ptrs = tuple(
        tensor.data_ptr()
        for tensor in (
            first._segment_graph_coalesced_T_all,
            first._segment_graph_coalesced_cs_all,
            first._segment_graph_coalesced_active_all,
            first._segment_graph_coalesced_topk_all,
        )
    )
    slice_ids = tuple(id(view) for state in first._segment_graph_coalesced_views for view in state)
    Model_LSMixin._decode_graph_set_per_token(
        tb_slice,
        {"cache_seqlens": torch.tensor([10], dtype=torch.int32)},
        torch.device("cpu"),
    )

    assert backing_ptrs == tuple(
        tensor.data_ptr()
        for tensor in (
            first._segment_graph_coalesced_T_all,
            first._segment_graph_coalesced_cs_all,
            first._segment_graph_coalesced_active_all,
            first._segment_graph_coalesced_topk_all,
        )
    )
    assert slice_ids == tuple(
        id(view) for state in first._segment_graph_coalesced_views for view in state
    )
    assert first._decode_graph_T.item() == second._decode_graph_T.item() == 11
    assert first._latent_graph_idx.item() == second._latent_graph_idx.item() == 10
    assert first._b12x_static_active.item() == 5
    assert second._b12x_static_active.item() == 9


def test_concurrent_segment_state_keeps_private_layer_row_views(monkeypatch):
    monkeypatch.setenv("GLM_DSA_SPARSE", "0")
    first = _bare_mla()
    second = _bare_mla()
    first.glm_indexer_topk = 5
    second.glm_indexer_topk = 9
    tb_slice = [
        (types.SimpleNamespace(attn=first), 0, 0),
        (types.SimpleNamespace(attn=second), 0, 1),
    ]
    params = {
        "cache_seqlens": torch.tensor([2046, 2048], dtype=torch.int32),
        "block_table": torch.zeros(2, 16, dtype=torch.int32),
        "cache": types.SimpleNamespace(num_slots=4),
    }
    model = types.SimpleNamespace()

    live_T, buckets = Model_LSMixin._decode_graph_set_per_batch(
        model, tb_slice, params, torch.device("cpu"), 2
    )
    first._segment_graph_bind_batch_row(0, live_T[0])
    first_row0 = (first._decode_graph_T, first._latent_graph_idx)
    first._segment_graph_bind_batch_row(1, live_T[1])
    first_row1 = (first._decode_graph_T, first._latent_graph_idx)
    second._segment_graph_bind_batch_row(0, live_T[0])

    assert live_T == (2047, 2049)
    assert buckets == (2048, 4096)
    # Backing arrays are sized once for the full row capacity (num_slots=4);
    # only the live batch width is staged.
    assert first._segment_graph_batch_T_all.shape == (2, 4)
    assert first._segment_graph_batch_T_all[:, :2].tolist() == [
        [2047, 2049], [2047, 2049]
    ]
    assert first._segment_graph_batch_cs_all[:, :2].tolist() == [
        [2046, 2048], [2046, 2048]
    ]
    assert first._segment_graph_batch_active_all[:, :2].tolist() == [
        [5, 5], [9, 9]
    ]
    assert first_row0[0].data_ptr() != first_row1[0].data_ptr()
    assert first_row0[1].data_ptr() != first_row1[1].data_ptr()
    assert second._decode_graph_T.data_ptr() != first_row0[0].data_ptr()
    assert second._decode_graph_T.item() == 2047

    # Width transitions must restage content in place, never reallocate the
    # backing pointers that live bucket graphs have captured.
    backing_ptrs = (
        first._segment_graph_batch_T_all.data_ptr(),
        first._segment_graph_batch_cs_all.data_ptr(),
        first._segment_graph_batch_active_all.data_ptr(),
    )
    params_b4 = dict(params)
    params_b4["cache_seqlens"] = torch.tensor(
        [100, 200, 300, 400], dtype=torch.int32
    )
    live_T4, _ = Model_LSMixin._decode_graph_set_per_batch(
        model, tb_slice, params_b4, torch.device("cpu"), 4
    )
    assert live_T4 == (101, 201, 301, 401)
    assert backing_ptrs == (
        first._segment_graph_batch_T_all.data_ptr(),
        first._segment_graph_batch_cs_all.data_ptr(),
        first._segment_graph_batch_active_all.data_ptr(),
    )
    assert first._segment_graph_batch_T_all.tolist() == [
        [101, 201, 301, 401], [101, 201, 301, 401]
    ]


def test_concurrent_segment_state_rejects_multi_token_windows():
    with pytest.raises(RuntimeError, match="decode seqlen=1 only"):
        Model_LSMixin._decode_graph_set_per_batch(
            types.SimpleNamespace(),
            [],
            {
                "cache_seqlens": torch.tensor([8, 8], dtype=torch.int32),
                "cache": types.SimpleNamespace(num_slots=4),
            },
            torch.device("cpu"),
            2,
            seqlen=2,
        )


def test_concurrent_mla_mixed_dense_sparse_rows_use_row_epilog(monkeypatch):
    monkeypatch.setenv("GLM_CONCURRENT_BATCHED_MLA", "1")
    monkeypatch.setenv("GLM_CONCURRENT_BATCHED_ATTN", "1")
    monkeypatch.setenv("GLM_DSA_SPARSE", "1")
    monkeypatch.setenv("GLM_DSA_GATHER", "1")
    monkeypatch.setenv("GLM_DSA_GATHER_MIN_CTX", "32768")
    attn = _bare_mla()
    projected = torch.zeros(2, 1, 1)
    attn._project_latent = types.MethodType(
        lambda _self, _x, _params: (projected,) * 5,
        attn,
    )
    attn._latent_rope = types.MethodType(
        lambda _self, q_nope, _q_rope, k_rope, _params: (q_nope, k_rope),
        attn,
    )
    epilog_flags = []

    def row_forward(
        _self, x, _bsz, _seqlen, _params, *, preprojected,
        return_concurrent_attn,
    ):
        assert preprojected is not None
        epilog_flags.append(return_concurrent_attn)
        return x

    attn._forward_cache_latent_impl = types.MethodType(row_forward, attn)
    x = torch.zeros(2, 1, 1)
    result = attn.forward_cache_latent(
        x,
        2,
        1,
        {
            "glm_paged_indexer_cache": True,
            "cache_seqlens": torch.tensor([33023, 4093], dtype=torch.int32),
            "block_table": torch.zeros(2, 130, dtype=torch.int32),
            "cache": types.SimpleNamespace(num_slots=4),
            "glm_concurrent_sequence_ids": (1, 2),
        },
    )

    assert epilog_flags == [False, False]
    assert torch.equal(result, x)


def test_segment_graph_state_modes_are_mutually_exclusive(monkeypatch):
    monkeypatch.setenv("GLM_DECODE_SEGMENT_STATE_SHARED", "1")
    monkeypatch.setenv("GLM_DECODE_SEGMENT_STATE_COALESCED", "1")

    try:
        Model_LSMixin._decode_graph_state_mode()
    except RuntimeError as exc:
        assert "mutually exclusive" in str(exc)
    else:
        raise AssertionError("expected mutually exclusive state modes to fail")


def test_segment_graph_mode_switch_restores_legacy_private_state(monkeypatch):
    monkeypatch.setenv("GLM_DSA_SPARSE", "0")
    monkeypatch.delenv("GLM_DECODE_SEGMENT_STATE_COALESCED", raising=False)
    monkeypatch.setenv("GLM_DECODE_SEGMENT_STATE_SHARED", "1")
    first = _bare_mla()
    second = _bare_mla()
    tb_slice = [
        (types.SimpleNamespace(attn=first), 0, 0),
        (types.SimpleNamespace(attn=second), 0, 1),
    ]

    Model_LSMixin._decode_graph_set_per_token(
        tb_slice,
        {"cache_seqlens": torch.tensor([8], dtype=torch.int32)},
        torch.device("cpu"),
    )
    assert first._decode_graph_T is second._decode_graph_T

    monkeypatch.delenv("GLM_DECODE_SEGMENT_STATE_SHARED", raising=False)
    Model_LSMixin._decode_graph_set_per_token(
        tb_slice,
        {"cache_seqlens": torch.tensor([9], dtype=torch.int32)},
        torch.device("cpu"),
    )

    assert first._decode_graph_T is not second._decode_graph_T
    assert first._latent_graph_idx is not second._latent_graph_idx
    assert first._decode_graph_T.item() == second._decode_graph_T.item() == 10
    assert first._latent_graph_idx.item() == second._latent_graph_idx.item() == 9


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_indexer_prefix_graph_outputs_survive_projection_workspace_reuse():
    class WorkspaceLinear:
        def __init__(self, in_features, out_features, device):
            self.weight = torch.randn(
                in_features, out_features, device=device, dtype=torch.float16
            )
            self.workspace = torch.empty(
                1, 1, out_features, device=device, dtype=torch.float16
            )

        def forward(self, x, params):
            value = x @ self.weight
            self.workspace.copy_(value)
            return self.workspace

        def clobber(self):
            self.workspace.fill_(-123)

    class IdentityNorm:
        @staticmethod
        def forward(x, params):
            return x

    device = torch.device("cuda:0")
    torch.manual_seed(0)
    attn = object.__new__(MLA)
    attn.device = device
    attn.hidden_size = 4
    attn.q_lora_rank = 4
    attn.glm_indexer_n_heads = 2
    attn.glm_indexer_head_dim = 4
    attn.glm_indexer_rope_dim = 2
    attn.glm_indexer_theta = 10000.0
    attn.glm_indexer_rope_interleave = False
    attn.glm_indexer_wq_b = WorkspaceLinear(4, 8, device)
    attn.glm_indexer_wk = WorkspaceLinear(4, 4, device)
    attn.glm_indexer_weights_proj = WorkspaceLinear(4, 2, device)
    attn.glm_indexer_k_norm = IdentityNorm()
    attn._segment_graph_active = False
    attn._segment_graph_state_cs = None
    attn._latent_graph_idx = None
    attn._idx_graph = None
    attn._idx_static_x = None
    attn._idx_static_qr = None
    attn._idx_static_pos = None
    attn._idx_out_q = None
    attn._idx_out_k = None
    attn._idx_out_wp = None

    x = torch.randn(1, 1, 4, device=device, dtype=torch.float16)
    q_resid = torch.randn(1, 1, 4, device=device, dtype=torch.float16)
    q, k, wp = attn._glm_indexer_decode_graphed(x, q_resid, {"position": 7})
    torch.cuda.synchronize(device)

    pointers = (q.data_ptr(), k.data_ptr(), wp.data_ptr())
    expected = tuple(t.clone() for t in (q, k, wp))
    attn.glm_indexer_wq_b.clobber()
    attn.glm_indexer_wk.clobber()
    attn.glm_indexer_weights_proj.clobber()
    torch.cuda.synchronize(device)
    for actual, reference in zip((q, k, wp), expected):
        torch.testing.assert_close(actual, reference)
    assert wp.data_ptr() != attn.glm_indexer_weights_proj.workspace.data_ptr()

    x2 = torch.randn_like(x)
    q_resid2 = torch.randn_like(q_resid)
    q2, k2, wp2 = attn._glm_indexer_decode_graphed(
        x2, q_resid2, {"position": 8}
    )
    torch.cuda.synchronize(device)
    assert (q2.data_ptr(), k2.data_ptr(), wp2.data_ptr()) == pointers
    assert not torch.equal(q2, expected[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_coalesced_decode_state_cuda_kernel_updates_heterogeneous_topk():
    from exllamav3.ext import exllamav3_ext as ext

    device = torch.device("cuda:0")
    T_all = torch.zeros(3, dtype=torch.int32, device=device)
    cs_all = torch.zeros(3, dtype=torch.int64, device=device)
    active_all = torch.zeros(3, dtype=torch.int32, device=device)
    topk_all = torch.tensor([4, 8, 16], dtype=torch.int32, device=device)

    ext.glm_decode_state_set_many(T_all, cs_all, active_all, topk_all, 7)
    torch.cuda.synchronize(device)

    assert T_all.tolist() == [7, 7, 7]
    assert cs_all.tolist() == [6, 6, 6]
    assert active_all.tolist() == [4, 7, 7]


def test_full_indexer_recomputes_each_decode_token_even_with_legacy_amortize_env(monkeypatch):
    monkeypatch.setenv("GLM_DSA_SPARSE", "1")
    monkeypatch.setenv("GLM_IDX_AMORTIZE", "4")
    attn = _bare_mla()
    attn.layer_idx = 0
    attn.glm_indexer_wq_b = object()
    attn.glm_indexer_skip_topk_offset = 0
    calls = []

    def indexer_forward(_x, _q_resid, _params, _persist, cache_only, select_limit=None):
        calls.append((cache_only, select_limit))
        return torch.tensor([[select_limit - 1]], dtype=torch.int32)

    attn._glm_indexer_forward = indexer_forward
    x = torch.zeros(1, 1, 1)
    params = {}

    first = attn._glm_dsa_topk(x, x, params, 17, persist=True)
    second = attn._glm_dsa_topk(x, x, params, 18, persist=True)

    assert calls == [(False, 17), (False, 18)]
    assert first.item() == 16
    assert second.item() == 17
    assert attn._glm_idx_cached_topk is second
    assert attn._glm_idx_cached_topk_pos == 17


def test_shared_indexer_reuses_full_layer_selection_within_same_token(monkeypatch):
    monkeypatch.setenv("GLM_DSA_SPARSE", "1")
    shared = _bare_mla()
    shared.layer_idx = 1
    shared.glm_indexer_wq_b = None
    topk = torch.tensor([[3, 7]], dtype=torch.int32)
    params = {
        "_glm_dsa_topk": topk,
        "_glm_dsa_topk_pos": 16,
    }
    x = torch.zeros(1, 1, 1)

    reused = shared._glm_dsa_topk(x, x, params, 17, persist=True)

    assert reused is topk
    assert params["_glm_dsa_topk"] is topk


def test_segment_graph_stages_cross_segment_topk_at_stable_address():
    model = types.SimpleNamespace()
    shared = _bare_mla()
    shared.glm_indexer_wq_b = None
    block = types.SimpleNamespace(attn=shared)
    first = torch.tensor([[2, 5, 9]], dtype=torch.int32)
    params = {
        "_glm_dsa_topk": first,
        "_glm_dsa_topk_pos": 16,
        "_glm_dsa_topk_meta": {"producer_layer": 26},
    }

    boundary = Model_LSMixin._decode_graph_stage_incoming_topk(
        model, [(block, 0, 27)], params, torch.device("cpu")
    )
    staged_ptr = boundary["topk"].data_ptr()
    params["_glm_dsa_topk"] = torch.tensor([[1, 1, 1]], dtype=torch.int32)
    Model_LSMixin._decode_graph_restore_incoming_topk(params, boundary)

    assert params["_glm_dsa_topk"].data_ptr() == staged_ptr
    assert torch.equal(params["_glm_dsa_topk"], first)
    assert params["_glm_dsa_topk_meta"] == {"producer_layer": 26}


def test_concurrent_segment_graph_stages_cross_segment_topk_per_row():
    model = types.SimpleNamespace()
    shared = _bare_mla()
    shared.glm_indexer_wq_b = None
    block = types.SimpleNamespace(attn=shared)
    row_params = [
        {
            "_glm_dsa_topk": torch.tensor([[2, 5, 9]], dtype=torch.int32),
            "_glm_dsa_topk_pos": 16,
            "_glm_dsa_topk_meta": {"producer_layer": 26},
        },
        {
            "_glm_dsa_topk": torch.tensor([[1, 7, 11]], dtype=torch.int32),
            "_glm_dsa_topk_pos": 31,
            "_glm_dsa_topk_meta": {"producer_layer": 30},
        },
    ]
    params = {
        "glm_concurrent_segment_graph": True,
        "_glm_concurrent_row_params": row_params,
    }

    boundary = Model_LSMixin._decode_graph_stage_incoming_topk(
        model, [(block, 0, 27)], params, torch.device("cpu")
    )
    staged_ptr = boundary["topk"].data_ptr()
    for rp in row_params:
        rp["_glm_dsa_topk"] = torch.zeros(1, 3, dtype=torch.int32)
    Model_LSMixin._decode_graph_restore_incoming_topk(params, boundary)

    assert boundary["topk"].shape == (2, 3)
    assert row_params[0]["_glm_dsa_topk"].data_ptr() == staged_ptr
    assert row_params[1]["_glm_dsa_topk"].data_ptr() != staged_ptr
    assert row_params[0]["_glm_dsa_topk"].tolist() == [[2, 5, 9]]
    assert row_params[1]["_glm_dsa_topk"].tolist() == [[1, 7, 11]]
    assert row_params[1]["_glm_dsa_topk_pos"] == 31


def test_concurrent_segment_graph_publishes_outgoing_topk_per_row():
    outgoing = (
        {"topk": torch.tensor([[3, 7]], dtype=torch.int32), "meta": {}},
        {"topk": torch.tensor([[5, 9]], dtype=torch.int32), "meta": {}},
    )
    row_params = [{}, {}]
    params = {"_glm_concurrent_row_params": row_params}
    graph_state = {
        "outgoing_batch_rows": outgoing,
        "outgoing_has_full_indexer": True,
    }

    Model_LSMixin._decode_graph_publish_outgoing_topk(
        params, graph_state, (17, 33)
    )

    assert row_params[0]["_glm_dsa_topk"] is outgoing[0]["topk"]
    assert row_params[1]["_glm_dsa_topk"] is outgoing[1]["topk"]
    assert row_params[0]["_glm_dsa_topk_pos"] == 16
    assert row_params[1]["_glm_dsa_topk_pos"] == 32
    assert row_params[1]["_glm_dsa_topk_meta"]["producer_L"] == 33


def test_segment_graph_does_not_stage_topk_when_segment_starts_full():
    model = types.SimpleNamespace()
    full = _bare_mla()
    full.glm_indexer_wq_b = object()
    block = types.SimpleNamespace(attn=full)
    params = {"_glm_dsa_topk": torch.tensor([[2, 5]], dtype=torch.int32)}

    boundary = Model_LSMixin._decode_graph_stage_incoming_topk(
        model, [(block, 0, 0)], params, torch.device("cpu")
    )

    assert boundary is None


def test_segment_graph_publishes_current_full_indexer_selection():
    outgoing = torch.tensor([[3, 7]], dtype=torch.int32)
    earlier = torch.tensor([[2, 5]], dtype=torch.int32)
    full_attn = types.SimpleNamespace(
        _glm_idx_cached_topk=None,
        _glm_idx_cached_topk_pos=-1,
    )
    params = {"_glm_dsa_topk": torch.tensor([[0, 1]], dtype=torch.int32)}
    graph_state = {
        "outgoing_topk": outgoing,
        "outgoing_topk_reused": True,
        "outgoing_topk_pos": 16,
        "outgoing_topk_meta": {"producer_layer": 58, "producer_L": 17},
        "full_indexer_topks": ((full_attn, earlier),),
        "outgoing_has_full_indexer": True,
    }

    Model_LSMixin._decode_graph_publish_outgoing_topk(params, graph_state, 33)

    assert params["_glm_dsa_topk"] is outgoing
    assert params["_glm_dsa_topk_reused"] is False
    assert params["_glm_dsa_topk_pos"] == 32
    assert params["_glm_dsa_topk_meta"]["producer_layer"] == 58
    assert params["_glm_dsa_topk_meta"]["producer_L"] == 33
    assert params["_glm_dsa_topk_meta"]["producer_pos"] == 32
    assert full_attn._glm_idx_cached_topk is earlier
    assert full_attn._glm_idx_cached_topk_pos == 32


def test_eager_segment_can_match_graph_bc_kernel_choice(monkeypatch):
    monkeypatch.setenv("GLM_DECODE_SEGMENT_GRAPH_EAGER_DISABLE_BC_DEVS", "1")
    seen = []

    class Block:
        device = torch.device("cuda:1")

        @staticmethod
        def prepare_for_device(x, params):
            return x

        @staticmethod
        def forward(x, params):
            seen.append(
                (
                    params.get("disable_gated_mlp_bc"),
                    __import__("os").environ.get("EXL_BSM_DISABLE_BC"),
                )
            )
            return x + 1

    params = {}
    result = Model_LSMixin._forward_ls_eager_group(
        object(), torch.zeros(1), params, [(Block(), 0, 0)], 0, 0
    )

    assert result.item() == 1
    assert seen == [(True, "1")]
    assert "disable_gated_mlp_bc" not in params
    assert "EXL_BSM_DISABLE_BC" not in __import__("os").environ


def test_eager_segment_stage_trace_uses_graph_comparison_schema():
    class Block:
        device = torch.device("cpu")
        attn = None

        @staticmethod
        def prepare_for_device(x, params):
            return x

        @staticmethod
        def forward(x, params):
            assert params["_ls_graph_debug_allow_eager_trace"]
            params["_ls_graph_debug_stage_refs"].append({
                "layer": 59,
                "event": "layer_output",
                "tensor": (x + 1).clone(),
            })
            return x + 1

    params = {
        "cache_seqlens": torch.tensor([32767], dtype=torch.int32),
        "_ls_graph_debug_replays": [],
        "_ls_graph_debug_stage_layers": {59},
    }
    result = Model_LSMixin._forward_ls_eager_group(
        object(), torch.zeros(1), params, [(Block(), 0, 59)], 0, 0
    )

    assert result.item() == 1
    assert "_ls_graph_debug_stage_refs" not in params
    assert "_ls_graph_debug_allow_eager_trace" not in params
    record = params["_ls_graph_debug_replays"][0]
    assert record["device"] is None
    assert record["live_T"] == 32768
    assert torch.equal(record["input"], torch.zeros(1))
    assert torch.equal(record["output"], torch.ones(1))
    assert record["stages"][0]["layer"] == 59
    assert record["stages"][0]["event"] == "layer_output"


def test_segment_graphs_keep_original_position_source_across_devices():
    first = object.__new__(TransformerBlock)
    first.device = torch.device("cuda:0")
    second = object.__new__(TransformerBlock)
    second.device = torch.device("cuda:2")
    original_positions = torch.tensor([32767], dtype=torch.int32)
    params = {"positions": original_positions}
    seen_sources = []

    class Harness:
        _forward_ls_graphed = Model_LSMixin._forward_ls_graphed

        @staticmethod
        def _forward_ls_transfer_hidden(x, _dev):
            return x

        @staticmethod
        def _forward_ls_graph_core(x, graph_params, _mods, _first, _last, dev):
            seen_sources.append(graph_params["_ls_graph_positions_source"])
            graph_params["positions"] = torch.tensor([dev.index], dtype=torch.int32)
            return x

        @staticmethod
        def _capture_glm_idx_topk_oracle(*_args):
            return 0

    Harness()._forward_ls_graphed(
        torch.zeros(1), params, [(first, 0, 0), (second, 0, 1)]
    )

    assert seen_sources == [original_positions, original_positions]
    assert params["positions"] is original_positions
    assert "_ls_graph_positions_source" not in params


def test_s4_segment_graphs_stage_and_restore_verifier_position_ids():
    block = object.__new__(TransformerBlock)
    block.device = torch.device("cuda:0")
    verify_positions = torch.tensor([[4096, 4097, 4098, 4099]], dtype=torch.int32)
    params = {"glm_verify_positions": verify_positions}
    seen = []

    class Harness:
        _forward_ls_graphed = Model_LSMixin._forward_ls_graphed

        @staticmethod
        def _forward_ls_transfer_hidden(x, _dev):
            return x

        @staticmethod
        def _forward_ls_graph_core(x, graph_params, _mods, _first, _last, _dev):
            seen.append(graph_params["_ls_graph_position_ids_source"])
            graph_params["position_ids"] = torch.zeros_like(verify_positions)
            return x

        @staticmethod
        def _capture_glm_idx_topk_oracle(*_args):
            return 0

    Harness()._forward_ls_graphed(
        torch.zeros(1, 4, 1), params, [(block, 0, 0)]
    )

    assert seen == [verify_positions]
    assert "position_ids" not in params
    assert "_ls_graph_position_ids_source" not in params


def test_segment_graph_stages_request_block_table_at_stable_address():
    model = types.SimpleNamespace()
    first = torch.tensor([[3, 7, 11]], dtype=torch.int32)
    params = {"block_table": first}

    staged = Model_LSMixin._decode_graph_stage_block_table(
        model, params, torch.device("cpu")
    )
    staged_ptr = staged.data_ptr()
    assert staged.dtype == torch.long
    assert torch.equal(staged, first.long())
    assert params["_segment_graph_block_table_long"] is staged

    second = torch.tensor([[13, 17, 19]], dtype=torch.int32)
    params["block_table"] = second
    replay_staged = Model_LSMixin._decode_graph_stage_block_table(
        model, params, torch.device("cpu")
    )

    assert replay_staged.data_ptr() == staged_ptr
    assert torch.equal(replay_staged, second.long())


def test_segment_graph_reallocates_staged_block_table_when_shape_changes():
    model = types.SimpleNamespace()
    params = {"block_table": torch.tensor([[1, 2]], dtype=torch.int32)}
    first = Model_LSMixin._decode_graph_stage_block_table(
        model, params, torch.device("cpu")
    )

    params["block_table"] = torch.tensor([[4, 5, 6]], dtype=torch.int32)
    second = Model_LSMixin._decode_graph_stage_block_table(
        model, params, torch.device("cpu")
    )

    assert second.shape == (1, 3)
    assert second is not first
    assert torch.equal(second, torch.tensor([[4, 5, 6]], dtype=torch.long))


def test_segment_graph_indexer_cache_write_uses_staged_row(monkeypatch):
    monkeypatch.setenv("GLM_DSA_SPARSE", "0")
    attn = _bare_mla()
    attn._segment_graph_active = True
    attn._latent_graph_idx = torch.tensor([4], dtype=torch.long)
    attn._glm_idx_kcache = torch.zeros(16, 3)
    attn._glm_idx_kcache_len = 5

    view = attn._glm_indexer_cache_update(torch.ones(1, 3), persist=True)

    assert torch.equal(attn._glm_idx_kcache[4], torch.ones(3))
    assert attn._glm_idx_kcache_len == 5
    assert view.shape == (16, 3)


def test_s4_segment_graph_indexer_cache_write_uses_staged_rows(monkeypatch):
    monkeypatch.setenv("GLM_DSA_SPARSE", "0")
    attn = _bare_mla()
    attn._segment_graph_active = True
    attn._latent_graph_idx = torch.tensor([4], dtype=torch.long)
    attn._glm_idx_kcache = torch.zeros(16, 3)
    attn._glm_idx_kcache_len = 8
    values = torch.arange(12, dtype=torch.float).view(4, 3)

    view = attn._glm_indexer_cache_update(
        values, persist=True, write_start=4, logical_end=8
    )

    assert torch.equal(attn._glm_idx_kcache[4:8], values)
    assert view.shape == (16, 3)


def test_eager_indexer_cache_update_rebases_by_token_position():
    attn = _bare_mla()
    attn._glm_idx_kcache = torch.full((12, 2), -1.0)
    attn._glm_idx_cached_topk = torch.ones(1, 1, dtype=torch.int32)
    attn._glm_idx_cached_topk_pos = 9
    attn._glm_gather_cached_topk = torch.ones(1, 1, dtype=torch.int32)
    attn._glm_gather_cached_topk_pos = 9
    attn._glm_gather_cached_latent = torch.ones(1, 2)
    attn._glm_gather_cached_L = 10

    cold = torch.tensor([[0.0, 0.5], [1.0, 1.5], [2.0, 2.5], [3.0, 3.5]])
    view = attn._glm_indexer_cache_update(
        cold,
        persist=True,
        write_start=0,
        logical_end=4,
    )
    assert torch.equal(view, cold)
    assert attn._glm_idx_kcache_len == 4

    # Simulate a previous request that continued to position 10, then revive a
    # four-token cached prefix and recompute its suffix at the true rows 4..6.
    attn._glm_idx_kcache[4:10] = -2.0
    attn._glm_idx_kcache_len = 10
    warm = torch.tensor([[40.0, 40.5], [50.0, 50.5], [60.0, 60.5]])
    view = attn._glm_indexer_cache_update(
        warm,
        persist=True,
        write_start=4,
        logical_end=7,
    )
    assert torch.equal(attn._glm_idx_kcache[4:7], warm)
    assert torch.equal(attn._glm_idx_kcache[7], torch.full((2,), -2.0))
    assert attn._glm_idx_kcache_len == 7
    assert view.shape == (7, 2)
    assert attn._glm_idx_cached_topk is None
    assert attn._glm_idx_cached_topk_pos == -1
    assert attn._glm_gather_cached_topk is None
    assert attn._glm_gather_cached_latent is None

    decode = torch.tensor([[70.0, 70.5]])
    view = attn._glm_indexer_cache_update(
        decode,
        persist=True,
        write_start=7,
        logical_end=8,
    )
    assert torch.equal(attn._glm_idx_kcache[7], decode[0])
    assert attn._glm_idx_kcache_len == 8
    assert view.shape == (8, 2)

    shorter = torch.tensor([[20.0, 20.5], [30.0, 30.5]])
    view = attn._glm_indexer_cache_update(
        shorter,
        persist=True,
        write_start=2,
        logical_end=4,
    )
    assert torch.equal(attn._glm_idx_kcache[2:4], shorter)
    assert attn._glm_idx_kcache_len == 4
    assert view.shape == (4, 2)


def test_paged_indexer_cache_isolates_concurrent_shared_prefix_tails():
    attn = _bare_mla()
    attn._glm_idx_kcache = torch.full((PAGE_SIZE * 2, 2), -1.0)
    attn._glm_idx_cached_topk = None
    attn._glm_idx_cached_topk_pos = -1
    attn._glm_gather_cached_topk = None
    attn._glm_gather_cached_topk_pos = -1
    attn._glm_gather_cached_latent = None
    attn._glm_gather_cached_L = -1

    paged = torch.zeros(3, PAGE_SIZE, 2)
    common = torch.arange(PAGE_SIZE * 2, dtype=torch.float).view(PAGE_SIZE, 2)
    paged[0].copy_(common)
    request_a = torch.tensor([[0, 1]], dtype=torch.long)
    request_b = torch.tensor([[0, 2]], dtype=torch.long)

    view_a = attn._glm_indexer_cache_update(
        torch.tensor([[1000.0, 1001.0]]),
        persist=True,
        write_start=PAGE_SIZE,
        logical_end=PAGE_SIZE + 1,
        paged_cache=paged,
        block_table=request_a,
        hydrate_from_paged=True,
    )
    assert torch.equal(view_a[:PAGE_SIZE], common)
    assert torch.equal(view_a[-1], torch.tensor([1000.0, 1001.0]))

    view_b = attn._glm_indexer_cache_update(
        torch.tensor([[2000.0, 2001.0]]),
        persist=True,
        write_start=PAGE_SIZE,
        logical_end=PAGE_SIZE + 1,
        paged_cache=paged,
        block_table=request_b,
        hydrate_from_paged=True,
    )
    assert torch.equal(view_b[:PAGE_SIZE], common)
    assert torch.equal(view_b[-1], torch.tensor([2000.0, 2001.0]))
    assert torch.equal(paged[1, 0], torch.tensor([1000.0, 1001.0]))
    assert torch.equal(paged[2, 0], torch.tensor([2000.0, 2001.0]))


def test_concurrent_indexer_slabs_append_without_rehydrating(monkeypatch):
    monkeypatch.setenv("GLM_CONCURRENT_INDEXER_SLABS", "1")
    attn = _bare_mla()
    attn._glm_idx_kcache = torch.full((8, 2), -1.0)
    paged = torch.zeros(2, PAGE_SIZE, 2)
    paged[0, :2] = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    block_table = torch.tensor([[0]], dtype=torch.long)

    first = attn._glm_indexer_cache_update(
        torch.tensor([[5.0, 6.0]]),
        persist=True,
        write_start=2,
        logical_end=3,
        paged_cache=paged,
        block_table=block_table,
        hydrate_from_paged=True,
        workspace_row=0,
        workspace_rows=2,
        workspace_owner=101,
    )
    assert torch.equal(
        first, torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    )

    # If the append path recopied the paged prefix, these sentinel values
    # would replace the already-owned slab prefix.
    paged[0, :2] = 99
    second = attn._glm_indexer_cache_update(
        torch.tensor([[7.0, 8.0]]),
        persist=True,
        write_start=3,
        logical_end=4,
        paged_cache=paged,
        block_table=block_table,
        hydrate_from_paged=True,
        workspace_row=0,
        workspace_rows=2,
        workspace_owner=101,
    )
    assert torch.equal(
        second,
        torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]),
    )
    assert second.data_ptr() == attn._glm_idx_kcache.data_ptr()


def test_concurrent_indexer_slab_owner_change_rehydrates(monkeypatch):
    monkeypatch.setenv("GLM_CONCURRENT_INDEXER_SLABS", "1")
    attn = _bare_mla()
    attn._glm_idx_kcache = torch.full((8, 2), -1.0)
    paged = torch.zeros(2, PAGE_SIZE, 2)
    paged[0, :2] = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    block_table = torch.tensor([[0]], dtype=torch.long)

    attn._glm_indexer_cache_update(
        torch.tensor([[5.0, 6.0]]), persist=True,
        write_start=2, logical_end=3,
        paged_cache=paged, block_table=block_table,
        hydrate_from_paged=True,
        workspace_row=0, workspace_rows=2, workspace_owner=101,
    )
    paged[0, :2] = torch.tensor([[11.0, 12.0], [13.0, 14.0]])
    view = attn._glm_indexer_cache_update(
        torch.tensor([[15.0, 16.0]]), persist=True,
        write_start=2, logical_end=3,
        paged_cache=paged, block_table=block_table,
        hydrate_from_paged=True,
        workspace_row=0, workspace_rows=2, workspace_owner=202,
    )

    assert torch.equal(
        view, torch.tensor([[11.0, 12.0], [13.0, 14.0], [15.0, 16.0]])
    )
    assert attn._glm_idx_slab_owners[0] == 202


def test_concurrent_indexer_slab_falls_back_for_global_score_kernel(monkeypatch):
    monkeypatch.setenv("GLM_CONCURRENT_INDEXER_SLABS", "1")
    monkeypatch.setenv("GLM_IDX_SCORE_KERNEL", "1")
    attn = _bare_mla()
    attn._glm_idx_kcache = torch.full((8, 2), -1.0)
    paged = torch.zeros(1, PAGE_SIZE, 2)
    paged[0, :2] = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    view = attn._glm_indexer_cache_update(
        torch.tensor([[5.0, 6.0]]), persist=True,
        write_start=2, logical_end=3,
        paged_cache=paged, block_table=torch.tensor([[0]]),
        hydrate_from_paged=True,
        workspace_row=0, workspace_rows=2, workspace_owner=101,
    )

    assert view.data_ptr() == attn._glm_idx_kcache.data_ptr()
    assert attn._glm_idx_workspace_mode == "global"
    assert torch.equal(
        view, torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    )


def test_concurrent_graph_indexer_slab_rejects_score_kernel_policy(monkeypatch):
    monkeypatch.setenv("GLM_CONCURRENT_DECODE_SEGMENT_GRAPH", "1")
    monkeypatch.setenv("GLM_IDX_SCORE_KERNEL", "1")
    attn = _bare_mla()
    attn._glm_idx_kcache = torch.full((8, 2), -1.0)
    paged = torch.zeros(2, PAGE_SIZE, 2)
    block_table = torch.tensor([[0]], dtype=torch.long)

    attn._glm_indexer_cache_update(
        torch.tensor([[1.0, 2.0]]), persist=True,
        write_start=0, logical_end=1,
        paged_cache=paged, block_table=block_table,
        hydrate_from_paged=True,
        workspace_row=0, workspace_rows=2, workspace_owner=101,
    )
    attn._segment_graph_active = True
    attn._latent_graph_idx = torch.tensor([1], dtype=torch.long)
    with pytest.raises(RuntimeError, match="captured Torch indexer tail"):
        attn._glm_indexer_cache_update(
            torch.tensor([[3.0, 4.0]]), persist=True,
            write_start=1, logical_end=2,
            paged_cache=paged, block_table=block_table,
            hydrate_from_paged=True,
            workspace_row=0, workspace_rows=2, workspace_owner=101,
        )


def test_deferred_paged_indexer_flushes_only_completed_pages():
    attn = _bare_mla()
    attn._glm_idx_kcache = torch.full((PAGE_SIZE * 2, 2), -1.0)
    attn._glm_idx_kcache_len = 0
    paged = torch.zeros(3, PAGE_SIZE, 2)
    block_table = torch.tensor([[2, 0]], dtype=torch.long)
    first = torch.arange((PAGE_SIZE + 1) * 2, dtype=torch.float).view(PAGE_SIZE + 1, 2)

    view = attn._glm_indexer_cache_update(
        first,
        persist=True,
        write_start=0,
        logical_end=PAGE_SIZE + 1,
        paged_cache=paged,
        block_table=block_table,
        defer_paged_write=True,
    )

    assert torch.equal(view, first)
    assert torch.equal(paged[2], first[:PAGE_SIZE])
    assert torch.count_nonzero(paged[0]) == 0

    tail = torch.arange((PAGE_SIZE - 1) * 2, dtype=torch.float).view(PAGE_SIZE - 1, 2) + 10000
    attn._glm_indexer_cache_update(
        tail,
        persist=True,
        write_start=PAGE_SIZE + 1,
        logical_end=PAGE_SIZE * 2,
        paged_cache=paged,
        block_table=block_table,
        defer_paged_write=True,
    )

    assert torch.equal(paged[0, 0], first[PAGE_SIZE])
    assert torch.equal(paged[0, 1:], tail)


def test_deferred_host_restore_hydrates_prefix_without_scattering_partial_tail():
    attn = _bare_mla()
    attn._glm_idx_kcache = torch.full((PAGE_SIZE * 2, 2), -1.0)
    attn._glm_idx_kcache_len = PAGE_SIZE * 2
    paged = torch.zeros(3, PAGE_SIZE, 2)
    common = torch.arange(PAGE_SIZE * 2, dtype=torch.float).view(PAGE_SIZE, 2)
    paged[1].copy_(common)
    block_table = torch.tensor([[1, 2]], dtype=torch.long)
    current = torch.tensor([[5000.0, 5001.0]])

    view = attn._glm_indexer_cache_update(
        current,
        persist=True,
        write_start=PAGE_SIZE,
        logical_end=PAGE_SIZE + 1,
        paged_cache=paged,
        block_table=block_table,
        hydrate_from_paged=True,
        defer_paged_write=True,
    )

    assert torch.equal(view[:PAGE_SIZE], common)
    assert torch.equal(view[-1], current[0])
    assert torch.count_nonzero(paged[2]) == 0

    decode = torch.tensor([[6000.0, 6001.0]])
    view = attn._glm_indexer_cache_update(
        decode,
        persist=True,
        write_start=PAGE_SIZE + 1,
        logical_end=PAGE_SIZE + 2,
        paged_cache=paged,
        block_table=block_table,
        hydrate_from_paged=False,
        defer_paged_write=True,
    )

    assert torch.equal(view[:PAGE_SIZE], common)
    assert torch.equal(view[PAGE_SIZE], current[0])
    assert torch.equal(view[PAGE_SIZE + 1], decode[0])
    assert torch.count_nonzero(paged[2]) == 0


def test_host_restore_invalidates_glm_derived_state():
    attn = _bare_mla()
    attn.cache_layers = [types.SimpleNamespace(cache_id=17)]
    attn._latent_contig_cache = torch.ones(2, 4)
    attn._latent_contig_cache_capacity_tokens = 2
    attn._b12x_plan = object()
    attn._b12x_storage = object()
    attn._b12x_cache = torch.ones(2, 1, 4, dtype=torch.uint8)
    attn._b12x_idx = torch.ones(1, 2, dtype=torch.int32)
    attn._b12x_graph = object()
    attn._b12x_graph_pv = torch.ones(1)
    attn._glm_idx_kcache = torch.ones(8, 2)
    attn._glm_idx_kcache_len = 8
    attn._glm_idx_cached_topk = torch.ones(1, 2, dtype=torch.int32)
    attn._glm_idx_cached_topk_pos = 7
    attn._glm_gather_cached_topk = attn._glm_idx_cached_topk
    attn._glm_gather_cached_latent = torch.ones(2, 4)
    attn._idx_graph = object()
    attn._idx_out_q = torch.ones(1)
    attn._idx_out_k = torch.ones(1)
    attn._idx_out_wp = torch.ones(1)
    attn._idx_tail_graphs = {8: object()}
    attn._idx_tail_outs = {8: torch.ones(1)}
    attn._idx_score_graph = object()

    attn.on_cache_pages_restored(17, (3, 1), (0, PAGE_SIZE))

    assert attn._latent_contig_cache is None
    assert attn._b12x_cache is None
    assert attn._b12x_plan is None
    assert attn._glm_idx_kcache is not None
    assert attn._glm_idx_kcache_len == 0
    assert attn._glm_idx_cached_topk is None
    assert attn._glm_gather_cached_latent is None
    assert attn._idx_graph is None
    assert attn._idx_out_q is None
    assert attn._idx_out_k is None
    assert attn._idx_out_wp is None
    assert attn._idx_tail_graphs == {}
    assert attn._idx_score_graph is None


def test_host_restore_lazily_hydrates_nonidentity_contiguous_latent():
    attn = _bare_mla()
    attn._b12x_latent_wanted = False
    attn.kv_lora_rank = 512
    attn.qk_rope_head_dim = 64
    attn.config = types.SimpleNamespace(num_hidden_layers=1)
    cache_layer = types.SimpleNamespace(max_num_tokens=PAGE_SIZE * 2, mla_q8=False)
    paged = torch.zeros(2, PAGE_SIZE, 1, 576)
    paged[0, :, 0, :].fill_(10)
    paged[1, :, 0, :].fill_(20)
    block_table = torch.tensor([[1, 0]], dtype=torch.long)
    params = {"_glm_host_pages_restored": {"cache_id": 17}}

    attn._glm_hydrate_host_restore_mirrors(
        params,
        cache_layer,
        paged,
        block_table,
        PAGE_SIZE + 1,
        True,
    )

    assert torch.equal(
        attn._latent_contig_cache[:PAGE_SIZE],
        torch.full((PAGE_SIZE, 576), 20.0),
    )
    assert torch.equal(attn._latent_contig_cache[PAGE_SIZE], torch.full((576,), 10.0))
    assert params["_glm_host_hydrated_layers"] == 1


def test_host_restore_lazily_hydrates_nonidentity_b12x_mirror():
    attn = _bare_mla()
    attn._b12x_latent_wanted = True
    attn.kv_lora_rank = 512
    attn.qk_rope_head_dim = 64
    attn.cache_layers = [types.SimpleNamespace(max_num_tokens=PAGE_SIZE * 2)]
    cache_layer = types.SimpleNamespace(max_num_tokens=PAGE_SIZE * 2, mla_q8=False)
    paged = torch.zeros(2, PAGE_SIZE, 1, 576)
    paged[0, :, 0, :].fill_(0.5)
    paged[1, :, 0, :].fill_(1.5)
    block_table = torch.tensor([[1, 0]], dtype=torch.long)
    params = {"_glm_host_pages_restored": {"cache_id": 17}}

    attn._glm_hydrate_host_restore_mirrors(
        params,
        cache_layer,
        paged,
        block_table,
        PAGE_SIZE + 1,
        False,
    )

    logical = torch.cat((
        torch.full((PAGE_SIZE, 576), 1.5),
        torch.full((1, 576), 0.5),
    ))
    expected = mla_module._pack_mla_kv(logical[:, :512], logical[:, 512:])
    assert torch.equal(attn._b12x_cache[:PAGE_SIZE + 1, 0, :], expected)
    assert params["_glm_host_hydrated_layers"] == 1


def test_segment_graph_paged_latent_write_uses_staged_row():
    attn = _bare_mla()
    attn._segment_graph_active = True
    attn._latent_graph_idx = torch.tensor([257], dtype=torch.long)
    cache = torch.zeros(2, 256, 1, 2)
    block_table = torch.tensor([[1, 0]], dtype=torch.long)
    latent = torch.tensor([[3.0, 7.0]])

    attn._latent_write_paged(cache, latent, 1, 1, block_table)

    assert torch.equal(cache[0, 1, 0], latent[0])
    assert torch.count_nonzero(cache) == 2


def test_s4_segment_graph_paged_latent_write_crosses_page_boundary():
    attn = _bare_mla()
    attn._segment_graph_active = True
    attn._latent_graph_idx = torch.tensor([PAGE_SIZE - 2], dtype=torch.long)
    cache = torch.zeros(2, PAGE_SIZE, 1, 2)
    block_table = torch.tensor([[1, 0]], dtype=torch.long)
    latent = torch.arange(8, dtype=torch.float).view(4, 2) + 1

    attn._latent_write_paged(cache, latent, 0, 4, block_table)

    assert torch.equal(cache[1, PAGE_SIZE - 2:, 0], latent[:2])
    assert torch.equal(cache[0, :2, 0], latent[2:])


def test_s4_segment_graph_contiguous_latent_write_uses_staged_rows():
    attn = _bare_mla()
    attn.kv_lora_rank = 1
    attn.qk_rope_head_dim = 1
    attn._segment_graph_active = True
    attn._latent_graph_idx = torch.tensor([5], dtype=torch.long)
    attn._latent_contig_cache = torch.zeros(12, 2)
    latent = torch.arange(8, dtype=torch.float).view(4, 2) + 1

    view = attn._latent_write_read_contig(latent, 5, 4, 12)

    assert torch.equal(attn._latent_contig_cache[5:9], latent)
    assert view.shape == (9, 2)


def test_s4_segment_graph_paged_indexer_write_uses_staged_rows():
    attn = _bare_mla()
    attn._segment_graph_active = True
    attn._latent_graph_idx = torch.tensor([PAGE_SIZE - 2], dtype=torch.long)
    cache = torch.zeros(2, PAGE_SIZE, 2)
    block_table = torch.tensor([[1, 0]], dtype=torch.long)
    values = torch.arange(8, dtype=torch.float).view(4, 2) + 1

    attn._indexer_write_paged(cache, values, 0, 4, block_table)

    assert torch.equal(cache[1, PAGE_SIZE - 2:], values[:2])
    assert torch.equal(cache[0, :2], values[2:])


def test_segment_graph_b12x_pack_uses_staged_row(monkeypatch):
    attn = _bare_mla()
    attn._segment_graph_active = True
    attn._latent_graph_idx = torch.tensor([6], dtype=torch.long)
    attn._b12x_cache = torch.zeros(12, 1, 5, dtype=torch.uint8)
    monkeypatch.setattr(attn, "_ensure_b12x_cache", lambda: None)
    monkeypatch.setattr(
        mla_module,
        "_pack_mla_kv",
        lambda _c, _k: torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.uint8),
    )

    attn._b12x_pack_new(torch.zeros(1, 1, 1), torch.zeros(1, 1, 1), 0, 1)

    assert torch.equal(
        attn._b12x_cache[6, 0],
        torch.tensor([1, 2, 3, 4, 5], dtype=torch.uint8),
    )


def test_s4_segment_graph_b12x_pack_uses_staged_rows(monkeypatch):
    attn = _bare_mla()
    attn._segment_graph_active = True
    attn._latent_graph_idx = torch.tensor([6], dtype=torch.long)
    attn._b12x_cache = torch.zeros(12, 1, 5, dtype=torch.uint8)
    packed = torch.arange(20, dtype=torch.uint8).view(4, 5) + 1
    monkeypatch.setattr(attn, "_ensure_b12x_cache", lambda: None)
    monkeypatch.setattr(mla_module, "_pack_mla_kv", lambda _c, _k: packed)

    attn._b12x_pack_new(torch.zeros(1, 4, 1), torch.zeros(1, 4, 1), 0, 4)

    assert torch.equal(attn._b12x_cache[6:10, 0], packed)


def test_s4_b12x_extend_clamp_tracks_replay_live_length():
    attn = _bare_mla()
    attn._segment_graph_active = True
    attn._decode_graph_T = torch.tensor([4100], dtype=torch.int32)
    selection = torch.tensor([[0, 4098, 4100, 9000]], dtype=torch.int32)

    first = attn._b12x_extend_clamp_selection(selection, L=4100)
    attn._decode_graph_T.fill_(4104)
    second = attn._b12x_extend_clamp_selection(selection, L=4100)

    assert torch.equal(first, torch.tensor([[0, 4098, 4099, 4099]], dtype=torch.int32))
    assert torch.equal(second, torch.tensor([[0, 4098, 4100, 4103]], dtype=torch.int32))


def test_concurrent_graph_state_matches_is_owner_agnostic(monkeypatch):
    monkeypatch.setenv("GLM_CONCURRENT_DECODE_SEGMENT_GRAPH", "1")
    monkeypatch.delenv("GLM_CONCURRENT_GRAPH_OWNER_KEY", raising=False)
    gs = {
        "cache_ptrs": (1, 2, 3),
        "state_mode": "batch",
        "sequence_ids": (0, 1),
        "transition_epoch": 7,
    }
    # New owners / later epoch replay the same graph once pointers and mode
    # match: per-request state is staged content, not captured identity.
    assert Model_LSMixin._decode_graph_state_matches(
        gs, (1, 2, 3), "batch", sequence_ids=(4, 5), transition_epoch=9
    )
    # Pointer or mode changes still invalidate.
    assert not Model_LSMixin._decode_graph_state_matches(
        gs, (1, 2, 4), "batch", sequence_ids=(0, 1), transition_epoch=7
    )
    assert not Model_LSMixin._decode_graph_state_matches(
        gs, (1, 2, 3), "coalesced", sequence_ids=(0, 1), transition_epoch=7
    )
    # Debug rollback: strict owner matching restores the old behavior.
    monkeypatch.setenv("GLM_CONCURRENT_GRAPH_OWNER_KEY", "1")
    assert not Model_LSMixin._decode_graph_state_matches(
        gs, (1, 2, 3), "batch", sequence_ids=(4, 5), transition_epoch=7
    )
    assert not Model_LSMixin._decode_graph_state_matches(
        gs, (1, 2, 3), "batch", sequence_ids=(0, 1), transition_epoch=9
    )
    # Production (concurrent graphs off) keeps strict matching regardless.
    monkeypatch.delenv("GLM_CONCURRENT_GRAPH_OWNER_KEY", raising=False)
    monkeypatch.delenv("GLM_CONCURRENT_DECODE_SEGMENT_GRAPH", raising=False)
    assert not Model_LSMixin._decode_graph_state_matches(
        gs, (1, 2, 3), "batch", sequence_ids=(4, 5), transition_epoch=7
    )


def test_concurrent_block_table_staging_keeps_fixed_backing(monkeypatch):
    monkeypatch.setenv("GLM_CONCURRENT_DECODE_SEGMENT_GRAPH", "1")
    monkeypatch.delenv("GLM_SEG_ASYNC_STAGE", raising=False)
    model = types.SimpleNamespace()
    dev = torch.device("cpu")
    cache = types.SimpleNamespace(num_slots=4, max_num_tokens=16 * PAGE_SIZE)

    params = {
        "cache": cache,
        "block_table": torch.arange(2 * 3, dtype=torch.int32).view(2, 3),
    }
    staged_b2 = Model_LSMixin._decode_graph_stage_block_table(model, params, dev)
    assert staged_b2.shape == (2, 16)
    assert staged_b2[:, :3].tolist() == params["block_table"].tolist()

    params_b4 = {
        "cache": cache,
        "block_table": torch.arange(4 * 5, dtype=torch.int32).view(4, 5),
    }
    staged_b4 = Model_LSMixin._decode_graph_stage_block_table(
        model, params_b4, dev
    )
    assert staged_b4.shape == (4, 16)
    assert staged_b4[:, :5].tolist() == params_b4["block_table"].tolist()
    # Same base pointer across width transitions: bucket graphs captured on
    # the B2 view stay valid when B4 restages.
    assert staged_b4.data_ptr() == staged_b2.data_ptr()

    params_b1 = {
        "cache": cache,
        "block_table": torch.arange(7, dtype=torch.int32).view(1, 7),
    }
    staged_b1 = Model_LSMixin._decode_graph_stage_block_table(
        model, params_b1, dev
    )
    assert staged_b1.shape == (1, 16)
    assert staged_b1.data_ptr() == staged_b2.data_ptr()
    assert staged_b1[0, :7].tolist() == list(range(7))


def test_concurrent_positions_staging_keeps_fixed_backing(monkeypatch):
    monkeypatch.setenv("GLM_CONCURRENT_DECODE_SEGMENT_GRAPH", "1")
    monkeypatch.delenv("GLM_SEG_ASYNC_STAGE", raising=False)
    model = types.SimpleNamespace()
    dev = torch.device("cpu")
    cache = types.SimpleNamespace(num_slots=4)

    params = {
        "cache": cache,
        "positions": torch.tensor([10, 20], dtype=torch.long),
    }
    Model_LSMixin._decode_graph_set_static_positions(model, params, dev)
    staged_b2 = params["positions"]
    assert staged_b2.shape == (2,)
    assert staged_b2.tolist() == [10, 20]

    params_b4 = {
        "cache": cache,
        "positions": torch.tensor([1, 2, 3, 4], dtype=torch.long),
    }
    Model_LSMixin._decode_graph_set_static_positions(model, params_b4, dev)
    staged_b4 = params_b4["positions"]
    assert staged_b4.shape == (4,)
    assert staged_b4.tolist() == [1, 2, 3, 4]
    assert staged_b4.data_ptr() == staged_b2.data_ptr()

    params_b1 = {
        "cache": cache,
        "positions": torch.tensor([99], dtype=torch.long),
    }
    Model_LSMixin._decode_graph_set_static_positions(model, params_b1, dev)
    staged_b1 = params_b1["positions"]
    assert staged_b1.shape == (1,)
    assert staged_b1.data_ptr() == staged_b2.data_ptr()
    assert staged_b1.tolist() == [99]
