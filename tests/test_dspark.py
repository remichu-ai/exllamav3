import copy
import json
import types
from pathlib import Path

import pytest
import torch

from exllamav3.architecture.dspark import DSparkConfig, DSparkModel
from exllamav3.generator.generator import Generator
from exllamav3.model.config import Config
from exllamav3.model.model import Model
from exllamav3.modules import Embedding, Linear
from exllamav3.modules.arch_specific.dspark import (
    DSparkDepthPolicy,
    DSparkDraftResult,
    DSparkInputLayer,
    DSparkOutputHead,
    DSparkPolicyArtifact,
    sequential_dspark_greedy,
)


def _raw_config(block_size=8):
    return {
        "architectures": ["DSparkDraftModel"],
        "aux_hidden_state_layer_ids": [8, 23, 39, 55, 70],
        "block_size": block_size,
        "confidence_head_with_markov": True,
        "draft_vocab_size": 154880,
        "enable_confidence_head": True,
        "markov_head_type": "vanilla",
        "markov_rank": 256,
        "mask_token_id": 154856,
        "target_hidden_size": None,
        "transformer_layer_config": {
            "head_dim": 64,
            "hidden_act": "silu",
            "hidden_size": 6144,
            "intermediate_size": 12288,
            "layer_types": ["full_attention"] * 5,
            "max_position_embeddings": 1048576,
            "num_attention_heads": 64,
            "num_hidden_layers": 5,
            "num_key_value_heads": 64,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {
                "rope_theta": 8000000,
                "rope_type": "default",
            },
            "use_sliding_window": False,
            "vocab_size": 154880,
        },
    }


def _write_config(tmp_path, config=None):
    path = tmp_path / "model"
    path.mkdir()
    (path / "config.json").write_text(
        json.dumps(config or _raw_config()),
        encoding="utf-8",
    )
    return path


def test_dspark_raw_config_loads_without_remote_code(tmp_path):
    config = Config.from_directory(str(_write_config(tmp_path)))

    assert isinstance(config, DSparkConfig)
    assert config.model_classes == {"text": DSparkModel}
    assert config.hidden_size == 6144
    assert config.intermediate_size == 12288
    assert config.head_dim == 64
    assert config.num_q_heads == 64
    assert config.num_kv_heads == 64
    assert config.num_hidden_layers == 5
    assert config.layer_types == ["full_attention"] * 5
    assert config.vocab_size == config.draft_vocab_size == 154880
    assert config.mask_token_id == 154856
    assert config.markov_rank == 256
    assert config.block_size == 8
    assert config.default_draft_size == 7
    assert config.max_position_embeddings == 1048576
    assert config.rope_settings.rope_theta == 8000000
    assert config.target_layer_ids == [7, 22, 38, 54, 69]


def test_dspark_block16_config_builds_full_proposal_block(tmp_path):
    config = Config.from_directory(str(_write_config(tmp_path, _raw_config(16))))
    model = Model.from_config(config)
    embedding = _RecordingEmbedding()
    model.input_layer.embedding = embedding
    params = {}
    output = model.input_layer.forward(
        torch.tensor([[1]], dtype=torch.long), params
    )

    assert config.block_size == 16
    assert config.default_draft_size == 15
    assert model.caps["default_draft_size"] == 15
    assert output.shape == (1, 16, 2)
    assert params["dspark_anchor_token_ids"].tolist() == [1]
    assert embedding.input_ids.tolist() == [[1] + [config.mask_token_id] * 15]


def test_dspark_model_reuses_dflash_backbone_with_owned_io(tmp_path):
    config = Config.from_directory(str(_write_config(tmp_path)))
    model = Model.from_config(config)

    assert isinstance(model, DSparkModel)
    assert isinstance(model.input_layer, DSparkInputLayer)
    assert isinstance(model.output_head, DSparkOutputHead)
    assert model.modules[0] is model.input_layer
    assert model.modules[-1] is model.output_head
    assert len(model.attn_modules) == 5
    assert model.last_kv_module_idx == 5
    assert model.caps["dflash_draft"] is True
    assert model.caps["dspark_draft"] is True
    assert model.caps["default_draft_size"] == 7
    assert model.draft_verifier_params["export_state_layers"] == {
        7,
        22,
        38,
        54,
        69,
    }


def test_dspark_quant_policy_has_one_head_and_36_heavy_linears(tmp_path):
    config = Config.from_directory(str(_write_config(tmp_path)))
    model = Model.from_config(config)

    linears = [module for root in model.modules for module in root if isinstance(module, Linear)]
    lm_heads = [module for module in linears if module.key == "lm_head"]
    assert len(lm_heads) == 1
    lm_head = lm_heads[0]
    heavy = [module for module in linears if module is not lm_head]

    assert len(heavy) == 36
    assert all(module.qmap is not None for module in heavy)
    assert all(module.qbits_key == "bits" for module in heavy)
    assert lm_head.qmap == "dspark.lm_head"
    assert lm_head.qbits_key == "head_bits"

    embeddings = [
        module
        for root in model.modules
        for module in root
        if isinstance(module, Embedding)
    ]
    assert [module.key for module in embeddings] == ["embed_tokens"]
    assert embeddings[0].qmap is None
    assert model.output_head._compile_prefixes() == (
        "lm_head",
        "markov_head.markov_w1",
        "markov_head.markov_w2",
        "confidence_head.proj",
    )


class _RecordingEmbedding:

    def __init__(self):
        self.input_ids = None
        self.device = torch.device("cpu")

    def forward(self, input_ids, _params, out_dtype=None):
        self.input_ids = input_ids.clone()
        return torch.zeros((*input_ids.shape, 2), dtype=out_dtype or torch.float32)


def test_dspark_input_builds_bonus_anchor_block_and_exports_anchor(tmp_path):
    config = Config.from_directory(str(_write_config(tmp_path)))
    model = Model.from_config(config)
    embedding = _RecordingEmbedding()
    model.input_layer.embedding = embedding
    params = {}

    output = model.input_layer.forward(torch.tensor([[321]], dtype=torch.long), params)

    assert output.shape == (1, 8, 2)
    assert params["dspark_anchor_token_ids"].tolist() == [321]
    assert embedding.input_ids.tolist() == [[321] + [config.mask_token_id] * 7]


def test_dspark_attachment_rejects_target_shape_mismatch(tmp_path):
    config = Config.from_directory(str(_write_config(tmp_path)))
    model = Model.from_config(config)
    target = types.SimpleNamespace(
        config=types.SimpleNamespace(vocab_size=config.vocab_size - 1, hidden_size=6144)
    )

    with pytest.raises(ValueError, match="vocabulary mismatch"):
        model.attach_to(target)


class _AttachedTarget:

    def __init__(self, vocab_size, hidden_size):
        self.config = types.SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
        )


def test_dspark_attachment_keeps_dflash_target_state_contract(tmp_path):
    config = Config.from_directory(str(_write_config(tmp_path)))
    model = Model.from_config(config)
    target = _AttachedTarget(config.vocab_size, config.target_hidden_size)

    model.attach_to(target)

    assert model.attached_model() is target
    assert model.input_layer.attached_model() is target


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("markov_head_type",), "gated", "markov_head_type='vanilla'"),
        (("enable_confidence_head",), False, "enable_confidence_head=true"),
        (
            ("confidence_head_with_markov",),
            False,
            "confidence_head_with_markov=true",
        ),
        (("draft_vocab_size",), 1000, "reduced draft vocabulary"),
        (("block_size",), 1, "block_size must be at least 2"),
        (
            ("transformer_layer_config", "layer_types"),
            ["sliding_attention"] + ["full_attention"] * 4,
            "five full_attention",
        ),
    ],
)
def test_dspark_config_rejects_unsupported_variants(
    tmp_path, path, value, message
):
    raw = copy.deepcopy(_raw_config())
    parent = raw
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value

    with pytest.raises(ValueError, match=message):
        Config.from_directory(str(_write_config(tmp_path, raw)))


def test_dspark_source_tensor_inventory_matches_checkpoint_contract(tmp_path):
    config = DSparkConfig(str(_write_config(tmp_path)))
    expected = config.source_tensor_shapes()

    assert len(expected) == 64
    assert expected["fc.weight"] == (6144, 30720)
    assert expected["embed_tokens.weight"] == (154880, 6144)
    assert expected["lm_head.weight"] == (154880, 6144)
    assert expected["markov_head.markov_w1.weight"] == (154880, 256)
    assert expected["markov_head.markov_w2.weight"] == (154880, 256)
    assert expected["confidence_head.proj.weight"] == (1, 6400)
    assert expected["confidence_head.proj.bias"] == (1,)


def test_dspark_source_tensor_audit_reports_retained_inventory(tmp_path):
    config = DSparkConfig(str(_write_config(tmp_path)))
    expected = config.source_tensor_shapes()
    filename = "fixture.safetensors"
    config.stc.tensor_file_map = {key: filename for key in expected}
    config.stc.file_headers = {
        filename: {
            key: {"shape": list(shape), "dtype": "BF16"}
            for key, shape in expected.items()
        }
    }

    inventory = config.audit_source_tensors()

    assert inventory["tensor_count"] == 64
    assert inventory["parameter_count"] == 3807067009
    assert inventory["ignored"] == []
    assert set(inventory["retained"]) == set(expected)


def test_dspark_source_tensor_audit_rejects_shape_drift(tmp_path):
    config = DSparkConfig(str(_write_config(tmp_path)))
    expected = config.source_tensor_shapes()
    expected["confidence_head.proj.weight"] = (1, 6399)
    filename = "fixture.safetensors"
    config.stc.tensor_file_map = {key: filename for key in expected}
    config.stc.file_headers = {
        filename: {
            key: {"shape": list(shape), "dtype": "BF16"}
            for key, shape in expected.items()
        }
    }

    with pytest.raises(ValueError, match="confidence_head.proj.weight"):
        config.audit_source_tensors()


def _sampler_tensors(batch=1, block_size=8):
    hidden = torch.zeros((batch, block_size, 2), dtype=torch.float32)
    hidden[:, 0, 0] = 1000  # row 0 must not be sampled
    hidden[:, 1:, 0] = 1
    anchor = torch.zeros((batch,), dtype=torch.long)
    lm_head = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    markov_w1 = torch.tensor([[0.0], [2.0], [-2.0]])
    markov_w2 = torch.tensor([[0.0], [-1.0], [1.0]])
    confidence_weight = torch.tensor([[0.0, 0.0, 1.0]])
    confidence_bias = torch.zeros((1,))
    return (
        hidden,
        anchor,
        lm_head,
        markov_w1,
        markov_w2,
        confidence_weight,
        confidence_bias,
    )


def test_dspark_sequential_recurrence_uses_sampled_previous_token():
    tensors = _sampler_tensors()
    result = sequential_dspark_greedy(*tensors)

    # Anchor 0 has no bias, so row 1 picks token 1. Token 1 then biases all
    # later rows toward token 2. Independent sampling would return seven 1s.
    assert result.tokens.tolist() == [[1, 2, 1, 2, 1, 2, 1]]
    expected_confidence = torch.sigmoid(
        torch.tensor([[0.0, 2.0, -2.0, 2.0, -2.0, 2.0, -2.0]])
    )
    assert torch.allclose(result.confidence, expected_confidence)
    assert result.lengths.tolist() == [7]


def test_dspark_sampler_skips_anchor_row_and_keeps_batches_isolated():
    tensors = list(_sampler_tensors(batch=2))
    tensors[1] = torch.tensor([0, 2], dtype=torch.long)
    result = sequential_dspark_greedy(*tensors)

    assert result.tokens[0].tolist() == [1, 2, 1, 2, 1, 2, 1]
    assert result.tokens[1].tolist() == [1, 2, 1, 2, 1, 2, 1]
    assert result.confidence[0, 0].item() == 0.5
    assert result.confidence[1, 0].item() < 0.5
    assert result.tokens.shape == (2, 7)


def test_dspark_sampler_supports_block16():
    tensors = _sampler_tensors(block_size=16)
    result = sequential_dspark_greedy(*tensors)

    assert result.tokens.tolist() == [[1, 2] * 7 + [1]]
    assert result.confidence.shape == (1, 15)
    assert result.lengths.tolist() == [15]


def test_dspark_sampler_rejects_transposed_markov_weight():
    tensors = list(_sampler_tensors())
    tensors[4] = tensors[4].T

    with pytest.raises(ValueError, match=r"markov_w2.*\[V, R\]"):
        sequential_dspark_greedy(*tensors)


def test_dspark_confidence_feature_order_is_hidden_then_markov():
    tensors = list(_sampler_tensors())
    tensors[5] = torch.tensor([[10.0, 0.0, 1.0]])
    result = sequential_dspark_greedy(*tensors)

    # Proposal hidden[0] is 1, and anchor Markov embedding is 0.
    assert torch.allclose(result.confidence[:, 0], torch.sigmoid(torch.tensor([10.0])))


def test_dspark_result_to_preserves_integer_dtypes():
    result = sequential_dspark_greedy(*_sampler_tensors())
    moved = result.to("cpu")

    assert moved.tokens.dtype == torch.long
    assert moved.confidence.dtype == torch.float32
    assert moved.lengths.dtype == torch.int32
    with pytest.raises(TypeError, match="tokens"):
        DSparkDraftResult(result.tokens.float(), result.confidence, result.lengths)


def test_dspark_second_request_has_no_sampler_side_state():
    tensors = list(_sampler_tensors())
    first = sequential_dspark_greedy(*tensors)
    tensors[1] = torch.tensor([2], dtype=torch.long)
    second = sequential_dspark_greedy(*tensors)

    assert first.confidence[0, 0].item() == 0.5
    assert second.confidence[0, 0].item() < 0.5
    assert first.tokens.data_ptr() != second.tokens.data_ptr()
    assert first.confidence.data_ptr() != second.confidence.data_ptr()


def test_dspark_depth_policy_selects_full_and_low_value_suffixes():
    policy = DSparkDepthPolicy(
        verifier_cost_ms=(10, 11, 12, 13, 14, 15, 16),
        baseline_cost_ms=10,
        draft_cost_ms=1,
        safety_margin=1.1,
    )
    confidence = torch.tensor([
        [0.99] * 7,
        [0.99, 0.01, 0.99, 0.99, 0.99, 0.99, 0.99],
    ])

    assert policy.select_lengths(confidence).tolist() == [7, 1]


def test_dspark_depth_policy_honors_marginal_cost_safety_boundary():
    policy = DSparkDepthPolicy(
        verifier_cost_ms=(10, 12, 14, 16, 18, 20, 22),
        baseline_cost_ms=10,
        safety_margin=1.25,
    )
    # The second proposal needs q2 * 10 >= 2 * 1.25, so q2=0.24 blocks it.
    confidence = torch.tensor([[1.0, 0.24, 1.0, 1.0, 1.0, 1.0, 1.0]])

    assert policy.select_lengths(confidence).item() == 1


class _HeadTensorStore:

    def __init__(self, tensors):
        self.tensors = tensors

    def has_tensor(self, key):
        return key in self.tensors

    def get_tensor(self, key, device, **_kwargs):
        return self.tensors[key].to(device)


class _RecordingQuantHead:

    def __init__(self):
        self.loaded = None

    def load(self, device, **kwargs):
        self.loaded = (device, kwargs)


def test_dspark_output_head_loads_raw_bf16_and_matches_primitive():
    tensors = _sampler_tensors()
    block_hidden, anchor, lm_head, markov_w1, markov_w2, conf_w, conf_b = tensors
    raw = {
        "lm_head.weight": lm_head.to(torch.bfloat16),
        "markov_head.markov_w1.weight": markov_w1.to(torch.bfloat16),
        "markov_head.markov_w2.weight": markov_w2.to(torch.bfloat16),
        "confidence_head.proj.weight": conf_w.to(torch.bfloat16),
        "confidence_head.proj.bias": conf_b.to(torch.bfloat16),
    }
    config = types.SimpleNamespace(stc=_HeadTensorStore(raw))
    head = DSparkOutputHead(
        config=config,
        hidden_size=2,
        vocab_size=3,
        markov_rank=1,
        block_size=8,
    )
    head.load(torch.device("cpu"))

    result, debug = head.sample(
        block_hidden.to(torch.bfloat16),
        anchor,
        return_debug=True,
    )
    expected = sequential_dspark_greedy(
        block_hidden.to(torch.bfloat16),
        anchor,
        *[tensor.to(torch.bfloat16) for tensor in tensors[2:]],
    )

    assert result.tokens.tolist() == [[1, 2, 1, 2, 1, 2, 1]]
    assert torch.equal(result.tokens, expected.tokens)
    assert torch.equal(result.confidence, expected.confidence)
    assert debug["base_logits"].shape == (1, 7, 3)
    assert debug["biased_logits"].shape == (1, 7, 3)
    assert debug["confidence_logits"].shape == (1, 7)
    assert head.raw_lm_head_weight.dtype == torch.bfloat16
    assert head.markov_w1_weight.dtype == torch.bfloat16


def test_dspark_output_head_materializes_lm_head_only_for_conversion():
    tensors = _sampler_tensors()
    _, _, lm_head, markov_w1, markov_w2, conf_w, conf_b = tensors
    raw = {
        "lm_head.weight": lm_head.to(torch.bfloat16),
        "markov_head.markov_w1.weight": markov_w1.to(torch.bfloat16),
        "markov_head.markov_w2.weight": markov_w2.to(torch.bfloat16),
        "confidence_head.proj.weight": conf_w.to(torch.bfloat16),
        "confidence_head.proj.bias": conf_b.to(torch.bfloat16),
    }
    head = DSparkOutputHead(
        config=types.SimpleNamespace(stc=_HeadTensorStore(raw)),
        hidden_size=2,
        vocab_size=3,
        markov_rank=1,
        block_size=8,
    )
    quant_head = _RecordingQuantHead()
    head.lm_head = quant_head

    head.load(torch.device("cpu"), for_conversion=True, load_slice=None)

    assert head.raw_lm_head_weight is None
    assert quant_head.loaded == (torch.device("cpu"), {"load_slice": None})
    assert head.markov_w1_weight.dtype == torch.bfloat16
    assert head.markov_w2_weight.dtype == torch.bfloat16
    assert head.confidence_weight.dtype == torch.bfloat16


def test_dspark_real_weight_reference_fixture_is_pinned():
    fixture_path = (
        Path(__file__).parent
        / "fixtures/dspark_glm52_output_head_reference.json"
    )
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))

    assert fixture["format_version"] == 1
    assert fixture["source"]["revision"] == (
        "a278cc09c65def2b23cabb6d2273d911a811135e"
    )
    assert fixture["source"]["model_sha256"] == (
        "f37949296ef25ea6549dbb81d3d3f4f5084a70358d26bd16a10ef42fa328311c"
    )
    assert fixture["references"]["speculators_commit"] == (
        "6030a44f2f25c53c031d82caa46631311c1a920a"
    )
    assert fixture["references"]["vllm_commit"] == (
        "bec0a4ede621bc9f1ec7be39b79ed2e286da4ca1"
    )
    assert fixture["input"]["block_hidden_sha256"] == (
        "bd95837a52af4c873da0376c5f8342d9ca28251d4cf5979e6204fd3f87a359a7"
    )
    assert fixture["output"]["draft_token_ids"] == [
        9850,
        38746,
        93870,
        20,
        98244,
        127011,
        80364,
    ]
    assert fixture["parity"] == {
        "draft_ids_exact": True,
        "base_logits_max_abs": 0.0,
        "biased_logits_max_abs": 0.0,
        "confidence_logits_max_abs": 0.0,
        "confidence_max_abs": 0.0,
        "vllm_style_markov_bias_exact": True,
    }


def _selection_generator(mode, depth=7):
    generator = object.__new__(Generator)
    generator.num_draft_tokens = depth
    generator.dspark_mode = mode
    generator.draft_ids_pinned = torch.empty((2, depth), dtype=torch.long)
    return generator


def _draft_result(lengths, depth=7):
    batch = len(lengths)
    tokens = torch.arange(batch * depth, dtype=torch.long).view(batch, depth)
    confidence = torch.full((batch, depth), 0.5, dtype=torch.float32)
    return DSparkDraftResult(
        tokens=tokens,
        confidence=confidence,
        lengths=torch.tensor(lengths, dtype=torch.int32),
    )


def test_dspark_dynamic_mode_requires_frozen_policy():
    with pytest.raises(ValueError, match="requires a frozen policy"):
        Generator._validate_dspark_mode("dynamic", None)
    with pytest.raises(ValueError, match="unsupported DSpark mode"):
        Generator._validate_dspark_mode("adaptive", None)
    with pytest.raises(TypeError, match="DSparkPolicyArtifact"):
        Generator._validate_dspark_mode("shadow", object())

    artifact = DSparkPolicyArtifact(
        policy=DSparkDepthPolicy(
            verifier_cost_ms=(10, 11, 12, 13, 14, 15, 16),
            baseline_cost_ms=10,
        ),
        source_revision="source-revision",
        source_sha256="source-sha256",
        target_model_hash="target-hash",
        code_commit="code-commit",
        calibration_metrics=(("brier", 0.1),),
    )
    Generator._validate_dspark_mode("dynamic", artifact)


@pytest.mark.parametrize("mode", ["fixed", "shadow"])
def test_dspark_fixed_and_shadow_modes_verify_all_seven(mode):
    generator = _selection_generator(mode)
    result = _draft_result([2])

    selected = generator._select_dspark_draft_tokens(result)

    assert selected.shape == (1, 7)
    assert torch.equal(selected, result.tokens)


def test_dspark_shadow_mode_verifies_full_block16_proposal_set():
    generator = _selection_generator("shadow", depth=15)
    result = _draft_result([3], depth=15)

    selected = generator._select_dspark_draft_tokens(result)

    assert selected.shape == (1, 15)
    assert torch.equal(selected, result.tokens)


@pytest.mark.parametrize("selected_length", [1, 4, 7])
def test_dspark_dynamic_mode_crops_only_the_contiguous_suffix(selected_length):
    generator = _selection_generator("dynamic")
    result = _draft_result([selected_length])

    selected = generator._select_dspark_draft_tokens(result)

    assert selected.shape == (1, selected_length)
    assert torch.equal(selected, result.tokens[:, :selected_length])


def test_dspark_dynamic_multi_request_falls_back_to_fixed_depth():
    generator = _selection_generator("dynamic")
    result = _draft_result([1, 4])

    selected = generator._select_dspark_draft_tokens(result)

    assert selected.shape == (2, 7)
    assert torch.equal(selected, result.tokens)
