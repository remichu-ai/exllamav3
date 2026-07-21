from __future__ import annotations

import torch

from ..model.config import Config, no_default
from ..modules.arch_specific.dspark import DSparkInputLayer, DSparkOutputHead
from ..util.rope import RopeStyle
from .dflash import DFlashModel


class DSparkConfig(Config):
    arch_string = "DSparkDraftModel"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        super().__init__(
            directory,
            {"text": DSparkModel},
            **kwargs,
        )

        transformer = self.read_cfg(dict, "transformer_layer_config", no_default)

        # Qwen3 draft backbone
        self.head_dim = self.read_cfg(int, "transformer_layer_config->head_dim", None)
        self.hidden_size = self.read_cfg(
            int, "transformer_layer_config->hidden_size", no_default
        )
        self.num_q_heads = self.read_cfg(
            int, "transformer_layer_config->num_attention_heads", no_default
        )
        self.num_kv_heads = self.read_cfg(
            int,
            "transformer_layer_config->num_key_value_heads",
            self.num_q_heads,
        )
        if not self.head_dim:
            self.head_dim = self.hidden_size // self.num_q_heads

        self.assert_cfg(
            str, "transformer_layer_config->hidden_act", "silu", True
        )
        self.intermediate_size = self.read_cfg(
            int, "transformer_layer_config->intermediate_size", no_default
        )
        self.rms_norm_eps = self.read_cfg(
            float, "transformer_layer_config->rms_norm_eps", no_default
        )
        self.num_hidden_layers = self.read_cfg(
            int, "transformer_layer_config->num_hidden_layers", no_default
        )
        self.layer_types = self.read_cfg(
            list, "transformer_layer_config->layer_types", no_default
        )
        if self.num_hidden_layers != 5 or self.layer_types != ["full_attention"] * 5:
            raise ValueError(
                "DSpark currently requires exactly five full_attention draft layers"
            )

        use_sliding_window = self.read_cfg(
            bool, "transformer_layer_config->use_sliding_window", False
        )
        if use_sliding_window:
            raise ValueError("DSpark sliding-window draft attention is not supported")
        self.sliding_window = -1

        # Full-vocabulary, bonus-anchor DSpark contract
        self.vocab_size = self.read_cfg(
            int, "transformer_layer_config->vocab_size", no_default
        )
        self.draft_vocab_size = self.read_cfg(int, "draft_vocab_size", no_default)
        if self.draft_vocab_size != self.vocab_size:
            raise ValueError(
                "DSpark reduced draft vocabulary or non-identity token remapping "
                f"is not supported: draft_vocab_size={self.draft_vocab_size}, "
                f"target vocab_size={self.vocab_size}"
            )

        self.mask_token_id = self.read_cfg(int, "mask_token_id", no_default)
        if not 0 <= self.mask_token_id < self.vocab_size:
            raise ValueError(
                f"DSpark mask_token_id {self.mask_token_id} is outside the vocabulary"
            )

        self.block_size = self.read_cfg(int, "block_size", no_default)
        if self.block_size < 2:
            raise ValueError(
                f"DSpark block_size must be at least 2, got {self.block_size}"
            )

        self.markov_rank = self.read_cfg(int, "markov_rank", no_default)
        if self.markov_rank <= 0:
            raise ValueError(f"DSpark markov_rank must be positive, got {self.markov_rank}")
        self.markov_head_type = self.read_cfg(str, "markov_head_type", no_default)
        if self.markov_head_type != "vanilla":
            raise ValueError(
                "DSpark currently supports only markov_head_type='vanilla', "
                f"got {self.markov_head_type!r}"
            )

        self.enable_confidence_head = self.read_cfg(
            bool, "enable_confidence_head", no_default
        )
        if not self.enable_confidence_head:
            raise ValueError("DSpark requires enable_confidence_head=true")
        self.confidence_head_with_markov = self.read_cfg(
            bool, "confidence_head_with_markov", no_default
        )
        if not self.confidence_head_with_markov:
            raise ValueError("DSpark requires confidence_head_with_markov=true")

        self.aux_hidden_state_layer_ids = self.read_cfg(
            list, "aux_hidden_state_layer_ids", no_default
        )
        if (
            len(self.aux_hidden_state_layer_ids) != 5
            or not all(
                isinstance(layer_id, int) and layer_id > 0
                for layer_id in self.aux_hidden_state_layer_ids
            )
        ):
            raise ValueError(
                "DSpark aux_hidden_state_layer_ids must contain five positive integers"
            )
        # Speculators names target-block inputs. ExL exports post-block outputs.
        self.target_layer_ids = [
            layer_id - 1 for layer_id in self.aux_hidden_state_layer_ids
        ]

        target_hidden_size = self.read_cfg(int, "target_hidden_size", None)
        self.target_hidden_size = target_hidden_size or self.hidden_size
        self.max_position_embeddings = self.read_cfg(
            int,
            "transformer_layer_config->max_position_embeddings",
            self.default_max_position_embeddings(),
        )
        self.rope_settings = self.read_rope_settings_default(
            RopeStyle.NEOX,
            config_dict=transformer,
        )

        self.default_draft_size = self.block_size - 1
        self.vision = None

    def source_tensor_shapes(self) -> dict[str, tuple[int, ...]]:
        """Expected raw Speculators checkpoint tensors, without loading them."""
        hidden = self.hidden_size
        q_width = self.num_q_heads * self.head_dim
        kv_width = self.num_kv_heads * self.head_dim
        shapes = {
            "embed_tokens.weight": (self.vocab_size, hidden),
            "fc.weight": (
                hidden,
                self.target_hidden_size * len(self.target_layer_ids),
            ),
            "hidden_norm.weight": (hidden,),
            "norm.weight": (hidden,),
            "lm_head.weight": (self.draft_vocab_size, hidden),
            "markov_head.markov_w1.weight": (
                self.vocab_size,
                self.markov_rank,
            ),
            "markov_head.markov_w2.weight": (
                self.draft_vocab_size,
                self.markov_rank,
            ),
            "confidence_head.proj.weight": (
                1,
                hidden + self.markov_rank,
            ),
            "confidence_head.proj.bias": (1,),
        }
        for layer_idx in range(self.num_hidden_layers):
            prefix = f"layers.{layer_idx}"
            shapes.update({
                f"{prefix}.input_layernorm.weight": (hidden,),
                f"{prefix}.post_attention_layernorm.weight": (hidden,),
                f"{prefix}.self_attn.q_norm.weight": (self.head_dim,),
                f"{prefix}.self_attn.k_norm.weight": (self.head_dim,),
                f"{prefix}.self_attn.q_proj.weight": (q_width, hidden),
                f"{prefix}.self_attn.k_proj.weight": (kv_width, hidden),
                f"{prefix}.self_attn.v_proj.weight": (kv_width, hidden),
                f"{prefix}.self_attn.o_proj.weight": (hidden, q_width),
                f"{prefix}.mlp.gate_proj.weight": (self.intermediate_size, hidden),
                f"{prefix}.mlp.up_proj.weight": (self.intermediate_size, hidden),
                f"{prefix}.mlp.down_proj.weight": (hidden, self.intermediate_size),
            })
        return shapes

    def audit_source_tensors(self) -> dict:
        """Validate the raw BF16 checkpoint header and return its load policy."""
        expected = self.source_tensor_shapes()
        actual_keys = set(self.stc.tensor_file_map)
        expected_keys = set(expected)
        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(actual_keys - expected_keys)
        mismatched = {}
        non_bf16 = {}

        for key in sorted(expected_keys & actual_keys):
            filename = self.stc.tensor_file_map[key]
            metadata = self.stc.file_headers[filename][key]
            actual_shape = tuple(metadata["shape"])
            if actual_shape != expected[key]:
                mismatched[key] = {
                    "expected": expected[key],
                    "actual": actual_shape,
                }
            if metadata["dtype"] != "BF16":
                non_bf16[key] = metadata["dtype"]

        if missing or unexpected or mismatched or non_bf16:
            raise ValueError(
                "DSpark source tensor audit failed: "
                f"missing={missing}, unexpected={unexpected}, "
                f"mismatched={mismatched}, non_bf16={non_bf16}"
            )

        return {
            "retained": sorted(expected),
            "ignored": [],
            "tensor_count": len(expected),
            "parameter_count": sum(
                _shape_numel(shape) for shape in expected.values()
            ),
        }


class DSparkModel(DFlashModel):
    config_class = DSparkConfig

    def __init__(
        self,
        config: DSparkConfig,
        **kwargs,
    ):
        super().__init__(config, **kwargs)

        # Replace DFlash's target-borrowed embedding input with the
        # checkpoint-owned DSpark embedding while retaining its fc/hidden_norm
        # target-state projection used by update_kv_from_target().
        self.input_layer = DSparkInputLayer(
            config=config,
            hidden_size=config.hidden_size,
            target_state_size=config.target_hidden_size * len(config.target_layer_ids),
            vocab_size=config.vocab_size,
            mask_token_id=config.mask_token_id,
            rms_norm_eps=config.rms_norm_eps,
            block_size=config.block_size,
        )
        self.modules[0] = self.input_layer

        # DFlashModel already built the five-layer non-causal backbone and its
        # final norm. The output head is an identity in the module forward; the
        # generator explicitly calls sample_from_state() on the resulting
        # block hidden rows so proposals/confidence never live in model state.
        self.output_head = DSparkOutputHead(
            config=config,
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
            markov_rank=config.markov_rank,
            block_size=config.block_size,
        )
        self.modules.append(self.output_head)

        self.caps.update({
            "dspark_draft": True,
            "default_draft_size": config.default_draft_size,
        })

    def attach_to(self, target):
        if target.config.vocab_size != self.config.vocab_size:
            raise ValueError(
                "DSpark target/draft vocabulary mismatch: "
                f"target={target.config.vocab_size}, draft={self.config.vocab_size}"
            )
        if target.config.hidden_size != self.config.target_hidden_size:
            raise ValueError(
                "DSpark target hidden-size mismatch: "
                f"target={target.config.hidden_size}, "
                f"draft expects={self.config.target_hidden_size}"
            )
        super().attach_to(target)

    def sample_from_state(self, state: torch.Tensor, params: dict):
        anchor_token_ids = params.get("dspark_anchor_token_ids")
        if anchor_token_ids is None:
            raise ValueError("DSpark forward did not provide anchor token IDs")
        return self.output_head.sample(
            state,
            anchor_token_ids,
            params=params,
            policy=params.get("dspark_depth_policy"),
        )

    @staticmethod
    def get_additional_compiled_tensors(config: DSparkConfig) -> dict:
        # DSparkInputLayer compiles hidden_norm and embed_tokens together with
        # fc, so DFlashModel's hidden_norm extra-tensor workaround is not used.
        return {}


def _shape_numel(shape: tuple[int, ...]) -> int:
    numel = 1
    for dim in shape:
        numel *= dim
    return numel
