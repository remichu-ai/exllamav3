import types

import pytest
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.generator import Generator
from exllamav3.modules.arch_specific.dflash import dflash_target_uses_tp_dispatch
from exllamav3.modules.transformer import TransformerBlock
from GLM.bench_dflash_verify_window import _compare_logits, _parse_window_sizes


class _Page:

    def __init__(self, kv_position):
        self.ref_count = 1
        self.kv_position = kv_position
        self.sequence = torch.full((1, PAGE_SIZE), -1, dtype=torch.long)
        self.can_revert = False


def test_dflash_export_state_is_stable_after_residual_mutation():
    block = TransformerBlock(None, "export_snapshot", layer_idx=7)
    hidden = torch.arange(12, dtype=torch.float16).view(1, 2, 6)
    expected = hidden.clone()
    params = {"export_state_layers": {7}, "layer_instance": 0}

    output = block.forward(hidden, params)
    exported = params["export_states"][0]
    assert torch.equal(exported, expected)
    assert exported.data_ptr() != output.data_ptr()

    output.add_(100)
    assert torch.equal(exported, expected)


class _Sequence:

    def __init__(self, kv_position, capacity):
        self.kv_position = kv_position
        num_pages = (capacity + PAGE_SIZE - 1) // PAGE_SIZE
        self.allocated_pages = []
        for page_idx in range(num_pages):
            page_start = page_idx * PAGE_SIZE
            page_kv = min(max(kv_position - page_start, 0), PAGE_SIZE)
            self.allocated_pages.append(_Page(page_kv))
        self.block_index_tensor = torch.arange(
            num_pages, dtype=torch.int32
        ).view(1, -1)


class _Job:

    def __init__(self, start_position, draft_tokens, reject_idx=None):
        self.sequences = [
            _Sequence(start_position, start_position + draft_tokens.numel() + PAGE_SIZE)
        ]
        self._current_id = torch.tensor([[91]], dtype=torch.long)
        self._draft_tokens = draft_tokens
        self._reject_idx = reject_idx
        self._sample_idx = 0
        self.time_first_token = 0.0
        self.embeddings = []
        self.filters = []
        self.filter_futures = []
        self.logit_masks = []
        self.new_tokens = 0
        self.accepted_draft_tokens = 0
        self.rejected_draft_tokens = 0
        self.sampled_tokens = []

    def is_prefill_done(self):
        return True

    def get_max_seq_len(self):
        return self.sequences[0].kv_position + 1

    def get_input_ids_list(self, draft_tokens=None, idx=0, add_to_cache=False):
        ids = self._current_id
        if draft_tokens is not None:
            ids = torch.cat((ids, draft_tokens[idx:idx + 1]), dim=-1)
        if add_to_cache:
            remaining = ids.clone()
            position = self.sequences[0].kv_position
            while remaining.shape[-1]:
                page = self.sequences[0].allocated_pages[position // PAGE_SIZE]
                count = min(remaining.shape[-1], PAGE_SIZE - page.kv_position)
                page.sequence[:, page.kv_position:page.kv_position + count] = remaining[:, :count]
                page.kv_position += count
                position += count
                remaining = remaining[:, count:]
        return [ids]

    def prepare_logit_mask(self):
        pass

    def prepare_sampling_past_ids(self):
        pass

    def receive_logits(self, _logits):
        idx = self._sample_idx
        if idx < self._draft_tokens.numel():
            token = int(self._draft_tokens[0, idx].item())
            if idx == self._reject_idx:
                token += 1000
        else:
            token = 777
        return torch.tensor([[token]]), None, None, None

    def receive_sample(
        self,
        _token_logits,
        next_token,
        _next_k_tokens,
        _next_k_probs,
        _next_prob,
        _results,
    ):
        self._sample_idx += 1
        self.sampled_tokens.append(int(next_token.item()))
        self.sequences[0].kv_position += 1
        self.new_tokens += 1
        return False, next_token, False


class _TargetModel:

    def __init__(self):
        self.config = types.SimpleNamespace(architecture="GlmMoeDsaForCausalLM")
        self.caps = {}
        self.modules = []
        self.calls = []

    def __iter__(self):
        return iter(self.modules)

    def forward(self, input_ids, params):
        call_idx = len(self.calls) + 1
        seq_len = input_ids.shape[-1]
        params["export_states"] = [
            torch.full((1, seq_len, 1), call_idx * 10 + idx, dtype=torch.float32)
            for idx in range(5)
        ]
        self.calls.append({
            "mode": params.get("glm_forward_mode"),
            "num_tokens": params.get("glm_verify_num_tokens"),
            "cache_locs": params.get("glm_verify_cache_locs").clone(),
            "positions": params.get("glm_verify_positions").clone(),
            "capture_hidden": params.get("glm_capture_hidden"),
            "export_states": params["export_states"],
        })
        return torch.zeros((1, seq_len, 2048), dtype=torch.float32)


class _DraftModel:

    def __init__(self, dspark=False):
        self.caps = {"dflash_draft": True}
        if dspark:
            self.caps["dspark_draft"] = True
        export_layers = {7, 22, 38, 54, 69} if dspark else {1, 20, 38, 56, 75}
        self.draft_verifier_params = {"export_state_layers": export_layers}
        self.updates = []

    def update_kv_from_target(self, target_hidden, cache, lengths, params):
        cache_seqlens = params["cache_seqlens"].clone()
        cache.logical_lengths = cache_seqlens + torch.tensor(lengths, dtype=torch.int32)
        self.updates.append({
            "target_hidden": target_hidden,
            "lengths": list(lengths),
            "cache_seqlens": cache_seqlens,
        })


class _PageTable:

    def defrag(self):
        raise AssertionError("active test job must not trigger defrag")


def _generator(dspark=False):
    generator = object.__new__(Generator)
    generator.model = _TargetModel()
    generator.cache = object()
    generator.draft_model = _DraftModel(dspark=dspark)
    generator.draft_cache = types.SimpleNamespace(logical_lengths=None)
    generator.dflash_draft = True
    generator.dspark_draft = dspark
    generator.mtp_draft = False
    generator.mtp_generic_verify = False
    generator.glm_paged_indexer_cache = False
    generator.recurrent_cache = None
    generator.pending_jobs = []
    generator.active_jobs = []
    generator.pagetable = _PageTable()
    generator.staging_buffers = {}
    generator.mtp_verify_profile = {}
    generator.mtp_verify_windows = 0
    generator.mtp_verify_accept_pos = {}
    generator.mtp_sf_trace_windows = 0
    return generator


def _expected_page_lengths(absolute_length, num_pages):
    return [
        min(max(absolute_length - page_idx * PAGE_SIZE, 0), PAGE_SIZE)
        for page_idx in range(num_pages)
    ]


def _run_window(generator, block_size, reject_idx=None, start_position=255):
    draft_tokens = torch.arange(10, 10 + block_size - 1, dtype=torch.long).view(1, -1)
    job = _Job(start_position, draft_tokens, reject_idx=reject_idx)
    generator.active_jobs = [job]
    generator.num_draft_tokens = block_size - 1

    generator.iterate_gen([], draft_tokens)

    accepted_length = block_size if reject_idx is None else reject_idx + 1
    seq = job.sequences[0]
    assert seq.kv_position == start_position + accepted_length
    assert [page.kv_position for page in seq.allocated_pages] == _expected_page_lengths(
        start_position + accepted_length, len(seq.allocated_pages)
    )
    assert generator.draft_cache.logical_lengths.tolist() == [
        start_position + accepted_length
    ]
    assert generator.draft_model.updates[-1]["lengths"] == [accepted_length]
    assert job.accepted_draft_tokens == accepted_length - 1
    assert job.rejected_draft_tokens == block_size - accepted_length
    return job


@pytest.mark.parametrize("block_size", [2, 8, 16])
def test_dflash_glm_verify_constructs_full_accept_window(block_size):
    generator = _generator()
    _run_window(generator, block_size)

    call = generator.model.calls[-1]
    expected = torch.arange(255, 255 + block_size, dtype=torch.int32).view(1, -1)
    assert call["mode"] == "target_verify"
    assert call["num_tokens"] == block_size
    assert torch.equal(call["cache_locs"], expected)
    assert torch.equal(call["positions"], expected)
    assert call["capture_hidden"] is True
    assert len(call["export_states"]) == 5
    assert generator.mtp_verify_windows == 1
    assert generator.mtp_verify_accept_pos == {
        idx: 1 for idx in range(1, block_size)
    }


@pytest.mark.parametrize("reject_idx", [0, 7, 14])
def test_dflash_glm_verify_rewinds_first_middle_and_tail_rejections(reject_idx):
    generator = _generator()
    _run_window(generator, 16, reject_idx=reject_idx)


@pytest.mark.parametrize("reject_idx", [0, 3, 6])
def test_dspark_glm_verify_rewinds_first_middle_and_tail_rejections(reject_idx):
    generator = _generator(dspark=True)
    _run_window(generator, 8, reject_idx=reject_idx)


def test_dspark_glm_verify_uses_shifted_five_state_export_map():
    generator = _generator(dspark=True)
    _run_window(generator, 8)

    assert generator.draft_model.draft_verifier_params["export_state_layers"] == {
        7,
        22,
        38,
        54,
        69,
    }


@pytest.mark.parametrize("proposal_count", [1, 4, 7])
def test_dspark_suffix_windows_keep_target_sampling_authority(proposal_count):
    generator = _generator(dspark=True)
    job = _run_window(generator, proposal_count + 1, reject_idx=0)

    # The target deliberately returns draft[0] + 1000. The emitted token must
    # be that verified target token, never the confidence-selected draft token.
    assert job.sampled_tokens == [1010]
    assert job.accepted_draft_tokens == 0
    assert job.rejected_draft_tokens == proposal_count


def test_dflash_glm_verify_second_request_uses_fresh_state_and_positions():
    generator = _generator()
    _run_window(generator, 2, start_position=31)
    first_update = generator.draft_model.updates[-1]
    first_states = first_update["target_hidden"]

    _run_window(generator, 2, start_position=511)
    second_update = generator.draft_model.updates[-1]
    second_states = second_update["target_hidden"]

    assert generator.model.calls[-1]["cache_locs"].tolist() == [[511, 512]]
    assert second_update["cache_seqlens"].tolist() == [511]
    assert all(first is not second for first, second in zip(first_states, second_states))
    assert [state[0, 0, 0].item() for state in first_states] == [10, 11, 12, 13, 14]
    assert [state[0, 0, 0].item() for state in second_states] == [20, 21, 22, 23, 24]


def test_glm_speculative_verify_predicate_keeps_mtp_draft_only_out():
    generator = _generator()
    draft_tokens = torch.ones((1, 1), dtype=torch.long)

    assert generator._glm_speculative_verify_active(draft_tokens)
    generator.dflash_draft = False
    generator.mtp_draft = True
    assert not generator._glm_speculative_verify_active(draft_tokens)
    generator.mtp_generic_verify = True
    assert generator._glm_speculative_verify_active(draft_tokens)
    generator.model.config.architecture = "Qwen3_5ForConditionalGeneration"
    assert not generator._glm_speculative_verify_active(draft_tokens)


def test_dflash_verify_window_size_parser_rejects_invalid_sweeps():
    assert _parse_window_sizes("2,4,8,16") == [2, 4, 8, 16]
    with pytest.raises(ValueError, match="must not repeat"):
        _parse_window_sizes("2,2")
    with pytest.raises(ValueError, match=">= 2"):
        _parse_window_sizes("1,2")


def test_dflash_verify_metrics_report_per_row_deltas():
    oracle = torch.tensor([[[0.0, 1.0, 2.0], [3.0, 2.0, 1.0]]])
    candidate = torch.tensor([[[0.5, 1.0, 2.0], [3.0, 0.0, 1.0]]])

    metrics = _compare_logits(oracle, candidate, topk=2)

    assert metrics["top1_agree"] == 1.0
    assert metrics["row_max_abs_logit"] == [0.5, 2.0]


def test_dflash_segmented_all_ls_target_uses_local_embedding_and_head():
    target = types.SimpleNamespace(loaded_tp=True, tp_producer=None)
    assert not dflash_target_uses_tp_dispatch(target)

    target.tp_producer = object()
    assert dflash_target_uses_tp_dispatch(target)
