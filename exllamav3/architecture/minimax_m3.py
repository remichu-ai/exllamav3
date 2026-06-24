from __future__ import annotations

from typing_extensions import override
import torch

from ..model.config import Config, no_default
from ..model.model import Model
from ..modules import RMSNorm, Embedding, TransformerBlock, Attention, BlockSparseMLP, GatedMLP, Linear
from ..modules.attn import prepare_for_attn
from ..util.file import read_dict
from ..util.rope import RopeStyle


class MiniMaxM3Config(Config):
    arch_string = "MiniMaxM3SparseForConditionalGeneration"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        super().__init__(
            directory,
            {"text": MiniMaxM3Model},
            **kwargs
        )

        self.text_config = self.config_dict.get("text_config", self.config_dict)

        self.tensor_prefix = "language_model." if self.stc.has_tensor("language_model.model.embed_tokens.weight") else ""
        self.model_key_prefix = f"{self.tensor_prefix}model"
        self.lm_head_key = f"{self.tensor_prefix}lm_head"

        # Attention params
        self.head_dim = self.read_text_cfg(int, "head_dim", None)
        self.hidden_size = self.read_text_cfg(int, "hidden_size", no_default)
        self.num_q_heads = self.read_text_cfg(int, "num_attention_heads", no_default)
        self.num_kv_heads = self.read_text_cfg(int, "num_key_value_heads", self.num_q_heads)
        self.assert_text_cfg(str, "qk_norm_type", "per_head", True)
        self.assert_text_cfg(bool, "use_gemma_norm", True, True)
        self.assert_text_cfg(bool, "attention_output_gate", False, True)

        if not self.head_dim:
            self.head_dim = self.hidden_size // self.num_q_heads

        # MLP/MoE params
        self.assert_text_cfg(str, "hidden_act", "swigluoai", True)
        self.dense_intermediate_size = self.read_text_cfg(int, "dense_intermediate_size", no_default)
        self.moe_intermediate_size = self.read_text_cfg(int, "intermediate_size", no_default)
        self.shared_intermediate_size = self.read_text_cfg(int, "shared_intermediate_size", self.moe_intermediate_size)
        self.num_experts = self.read_text_cfg(int, "num_local_experts", no_default)
        self.num_experts_per_tok = self.read_text_cfg(int, "num_experts_per_tok", no_default)
        self.n_shared_experts = self.read_text_cfg(int, "n_shared_experts", 0)
        self.assert_text_cfg(str, "scoring_func", "sigmoid", True)
        self.routed_scaling_factor = self.read_text_cfg(float, "routed_scaling_factor", 1.0)
        self.swiglu_alpha = self.read_text_cfg(float, "swiglu_alpha", 1.702)
        self.swiglu_beta = self.read_text_cfg(float, "swiglu_beta", 1.0)
        self.swiglu_limit = self.read_text_cfg(float, "swiglu_limit", 0.0)

        # Norms
        self.rms_norm_eps = self.read_text_cfg(float, "rms_norm_eps", no_default)
        self.gemma_norm_bias = 1.0

        # Layers
        self.num_hidden_layers = self.read_text_cfg(int, "num_hidden_layers", no_default)
        self.tie_word_embeddings = self.read_text_cfg(bool, "tie_word_embeddings", False)
        self.moe_layer_freq = self.read_text_cfg(list, "moe_layer_freq", [1] * self.num_hidden_layers)
        assert len(self.moe_layer_freq) == self.num_hidden_layers, \
            "MiniMax-M3 moe_layer_freq length must match num_hidden_layers"

        sparse_cfg = self.read_text_cfg(dict, "sparse_attention_config", {})
        self.sparse_attention_freq = sparse_cfg.get("sparse_attention_freq", [0] * self.num_hidden_layers)
        assert len(self.sparse_attention_freq) == self.num_hidden_layers, \
            "MiniMax-M3 sparse_attention_freq length must match num_hidden_layers"
        self.sparse_num_index_heads = sparse_cfg.get("sparse_num_index_heads", self.num_kv_heads)
        self.sparse_index_dim = sparse_cfg.get("sparse_index_dim", self.head_dim)
        self.sparse_block_size = sparse_cfg.get("sparse_block_size", 128)
        self.sparse_topk_blocks = sparse_cfg.get("sparse_topk_blocks", 16)
        self.sparse_init_blocks = sparse_cfg.get("sparse_init_block", sparse_cfg.get("sparse_init_blocks", 0))
        self.sparse_local_blocks = sparse_cfg.get("sparse_local_block", sparse_cfg.get("sparse_local_blocks", 1))

        # RoPE. MiniMax-M3 uses partial NeoX RoPE on the first rotary_dim dims.
        self.max_position_embeddings = self.read_text_cfg(
            int,
            "max_position_embeddings",
            self.max_position_embeddings
        )
        self.rope_settings = self.read_rope_settings_default(
            RopeStyle.NEOX,
            default_rope_theta = 10000.0,
            config_dict = self.text_config,
        )

    def read_text_cfg(self, *args):
        return read_dict(self.text_config, *args)

    def assert_text_cfg(self, expected_type, keys, expected_value, optional = False):
        value = self.read_text_cfg(expected_type, keys, None if optional else no_default)
        if value is None and optional:
            return
        if value != expected_value:
            raise ValueError(f"Key {keys} expected to have value {expected_value} but was {value}")

    def is_moe_layer(self, idx: int) -> bool:
        return bool(self.moe_layer_freq[idx])

    def has_sparse_index_tensors(self, idx: int) -> bool:
        return bool(self.sparse_attention_freq[idx])


class MiniMaxM3TextConfig(MiniMaxM3Config):
    arch_string = "MiniMaxM3SparseForCausalLM"


class MiniMaxM3Model(Model):
    config_class = MiniMaxM3Config

    def __init__(
        self,
        config: MiniMaxM3Config,
        **kwargs
    ):
        super().__init__(config, **kwargs)

        key_prefix = config.model_key_prefix

        self.modules += [
            Embedding(
                config = config,
                key = f"{key_prefix}.embed_tokens",
                vocab_size = config.vocab_size,
                hidden_size = config.hidden_size,
            )
        ]

        self.first_block_idx = len(self.modules)

        for idx in range(config.num_hidden_layers):
            layer_key = f"{key_prefix}.layers.{idx}"
            attn = Attention(
                config = config,
                key = f"{layer_key}.self_attn",
                layer_idx = idx,
                hidden_size = config.hidden_size,
                head_dim = config.head_dim,
                num_q_heads = config.num_q_heads,
                num_kv_heads = config.num_kv_heads,
                rope_settings = config.rope_settings,
                sm_scale = None,
                key_q = "q_proj",
                key_k = "k_proj",
                key_v = "v_proj",
                key_o = "o_proj",
                qmap = "block.attn",
                q_norm = RMSNorm(
                    config = config,
                    key = f"{layer_key}.self_attn.q_norm",
                    rms_norm_eps = config.rms_norm_eps,
                    constant_bias = config.gemma_norm_bias,
                ),
                k_norm = RMSNorm(
                    config = config,
                    key = f"{layer_key}.self_attn.k_norm",
                    rms_norm_eps = config.rms_norm_eps,
                    constant_bias = config.gemma_norm_bias,
                ),
                out_dtype = torch.float,
                select_hq_bits = 2,
            )
            if config.has_sparse_index_tensors(idx):
                self._register_index_tensors(config, attn, layer_key)

            self.modules += [
                TransformerBlock(
                    config = config,
                    key = layer_key,
                    layer_idx = idx,
                    attn_norm = RMSNorm(
                        config = config,
                        key = f"{layer_key}.input_layernorm",
                        rms_norm_eps = config.rms_norm_eps,
                        constant_bias = config.gemma_norm_bias,
                    ),
                    attn = attn,
                    mlp_norm = RMSNorm(
                        config = config,
                        key = f"{layer_key}.post_attention_layernorm",
                        rms_norm_eps = config.rms_norm_eps,
                        constant_bias = config.gemma_norm_bias,
                    ),
                    mlp = self._make_mlp(config, layer_key, idx),
                )
            ]

        self.last_kv_module_idx = len(self.modules) - 1

        head_alt_key = None
        if config.tie_word_embeddings and not self.config.stc.has_tensor(f"{config.lm_head_key}.weight"):
            head_alt_key = f"{key_prefix}.embed_tokens"

        self.modules += [
            RMSNorm(
                config = config,
                key = f"{key_prefix}.norm",
                rms_norm_eps = config.rms_norm_eps,
                out_dtype = torch.half,
                constant_bias = config.gemma_norm_bias,
            ),
            Linear(
                config = config,
                key = config.lm_head_key,
                qbits_key = "head_bits",
                alt_key = head_alt_key,
                in_features = config.hidden_size,
                out_features = config.vocab_size,
                qmap = "block",
                caps = {"logits_output": True}
            )
        ]

        self.logit_layer_idx = len(self.modules) - 1

        # Activate all experts during H capture pass in quantization
        self.calibration_all_experts = True

        # Dense attention fallback remains the runtime default; sparse indexer can be enabled with debug flags.
        self.caps.update({"supports_tp": True})

    @staticmethod
    def _register_index_tensors(config: MiniMaxM3Config, attn: Attention, layer_key: str):
        index_q = Linear(
            config = config,
            key = f"{layer_key}.self_attn.index_q_proj",
            in_features = config.hidden_size,
            out_features = config.sparse_num_index_heads * config.sparse_index_dim,
            qmap = None,
            select_hq_bits = 0,
            qgroup = f"{layer_key}.self_attn.index",
        )
        index_k = Linear(
            config = config,
            key = f"{layer_key}.self_attn.index_k_proj",
            in_features = config.hidden_size,
            out_features = config.sparse_index_dim,
            qmap = None,
            select_hq_bits = 0,
            qgroup = f"{layer_key}.self_attn.index",
        )
        index_q_norm = RMSNorm(
            config = config,
            key = f"{layer_key}.self_attn.index_q_norm",
            rms_norm_eps = config.rms_norm_eps,
            constant_bias = config.gemma_norm_bias,
        )
        index_k_norm = RMSNorm(
            config = config,
            key = f"{layer_key}.self_attn.index_k_norm",
            rms_norm_eps = config.rms_norm_eps,
            constant_bias = config.gemma_norm_bias,
        )
        attn.index_q_proj = index_q
        attn.index_k_proj = index_k
        attn.index_q_norm = index_q_norm
        attn.index_k_norm = index_k_norm
        attn.minimax_m3_sparse_block_size = config.sparse_block_size
        attn.minimax_m3_sparse_topk_blocks = config.sparse_topk_blocks
        attn.minimax_m3_sparse_init_blocks = config.sparse_init_blocks
        attn.minimax_m3_sparse_local_blocks = config.sparse_local_blocks
        attn.register_submodule(index_q)
        attn.register_submodule(index_k)
        attn.register_submodule(index_q_norm)
        attn.register_submodule(index_k_norm)

    @staticmethod
    def _make_mlp(config: MiniMaxM3Config, layer_key: str, idx: int):
        if not config.is_moe_layer(idx):
            return GatedMLP(
                config = config,
                key = f"{layer_key}.mlp",
                hidden_size = config.hidden_size,
                intermediate_size = config.dense_intermediate_size,
                key_up = "up_proj",
                key_gate = "gate_proj",
                key_down = "down_proj",
                qmap = "block.mlp",
                activation_fn = "swigluoai",
                act_limit = config.swiglu_limit,
                swiglu_alpha = config.swiglu_alpha,
                swiglu_beta = config.swiglu_beta,
            )

        shared_experts = None
        if config.n_shared_experts:
            shared_experts = GatedMLP(
                config = config,
                key = f"{layer_key}.block_sparse_moe.shared_experts",
                hidden_size = config.hidden_size,
                intermediate_size = config.shared_intermediate_size * config.n_shared_experts,
                key_up = "up_proj",
                key_gate = "gate_proj",
                key_down = "down_proj",
                qmap = "block.mlp.shared",
                activation_fn = "swigluoai",
                act_limit = config.swiglu_limit,
                swiglu_alpha = config.swiglu_alpha,
                swiglu_beta = config.swiglu_beta,
                out_dtype = torch.float,
            )

        return BlockSparseMLP(
            config = config,
            key = f"{layer_key}.block_sparse_moe",
            hidden_size = config.hidden_size,
            intermediate_size = config.moe_intermediate_size,
            num_experts = config.num_experts,
            num_experts_per_tok = config.num_experts_per_tok,
            key_up = "experts.{expert_idx}.w3",
            key_gate = "experts.{expert_idx}.w1",
            key_down = "experts.{expert_idx}.w2",
            key_routing_gate = "gate",
            key_e_score_bias = "e_score_correction_bias",
            qmap = "block.mlp",
            interm_dtype = torch.half,
            out_dtype = torch.float,
            activation_fn = "swigluoai",
            act_limit = config.swiglu_limit,
            swiglu_alpha = config.swiglu_alpha,
            swiglu_beta = config.swiglu_beta,
            router_type = "dots",
            routed_scaling_factor = config.routed_scaling_factor,
            shared_experts = shared_experts,
        )

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        input_ids = prepare_for_attn(input_ids, params)
        return input_ids

    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        p = ""
        if system_prompt:
            p += f"<|im_start|>system\n"
            p += f"{system_prompt}<|im_end|>\n"
        p += f"<|im_start|>user\n"
        p += f"{prompt}<|im_end|>\n"
        p += f"<|im_start|>assistant\n"
        return p


class MiniMaxM3TextModel(MiniMaxM3Model):
    config_class = MiniMaxM3TextConfig
