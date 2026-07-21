from __future__ import annotations
from typing_extensions import override
import torch

from ..model.config import Config, no_default
from ..model.model import Model
from ..util.rope import RopeStyle
from ..modules import (
    RMSNorm, LayerNorm, Embedding, TransformerBlock, GatedMLP, Linear, BlockSparseMLP, MLA,
)
from ..modules.attn import prepare_for_attn
from .glm_target_verify import normalize_glm_target_verify_params
from .glm5_moe_dsa_mtp import GlmMoeDsaMTPModel


class GlmMoeDsaConfig(Config):
    """
    Config for GLM-5.2 (GlmMoeDsaForCausalLM): MoE body + MLA attention + (later) DSA.

    Phase 1 reads only the MLA + MoE + norm fields needed for a decompressed dense
    MLA forward. DSA indexer / MTP fields are present in config.json but unused here.
    """
    arch_string = "GlmMoeDsaForCausalLM"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        super().__init__(
            directory,
            {"text": GlmMoeDsaModel, "mtp": GlmMoeDsaMTPModel},
            **kwargs,
        )

        # Base dims
        self.hidden_size = self.read_cfg(int, "hidden_size", no_default)
        self.num_hidden_layers = self.read_cfg(int, "num_hidden_layers", no_default)
        self.vocab_size = self.read_cfg(int, "vocab_size", no_default)
        self.tie_word_embeddings = self.read_cfg(bool, "tie_word_embeddings", False)
        self.rms_norm_eps = self.read_cfg(float, "rms_norm_eps", no_default)
        self.max_position_embeddings = self.read_cfg(int, "max_position_embeddings", 1048576)

        # MLA attention
        self.num_q_heads = self.read_cfg(int, "num_attention_heads", no_default)
        self.num_kv_heads = self.read_cfg(int, "num_key_value_heads", self.num_q_heads)
        self.qk_nope_head_dim = self.read_cfg(int, "qk_nope_head_dim", no_default)
        self.qk_rope_head_dim = self.read_cfg(int, "qk_rope_head_dim", no_default)
        self.v_head_dim = self.read_cfg(int, "v_head_dim", no_default)
        self.q_lora_rank = self.read_cfg(int, "q_lora_rank", no_default)
        self.kv_lora_rank = self.read_cfg(int, "kv_lora_rank", no_default)

        # RoPE: GPTJ (interleaved), applied to the qk_rope subspace only.
        self.rope_settings = self.read_rope_settings_default(
            RopeStyle.GPTJ,
            default_rope_theta = 8e6,
            override_head_dim = self.qk_rope_head_dim,
        )

        # MLP / MoE
        self.assert_cfg(str, "hidden_act", "silu", True)
        self.assert_cfg(bool, "norm_topk_prob", True, True)
        self.intermediate_size = self.read_cfg(int, "intermediate_size", no_default)
        self.moe_intermediate_size = self.read_cfg(int, "moe_intermediate_size", no_default)
        self.num_shared_experts = self.read_cfg(int, "n_shared_experts", 1)
        self.num_experts = self.read_cfg(int, "n_routed_experts", 256)
        self.num_experts_per_tok = self.read_cfg(int, "num_experts_per_tok", 8)
        self.first_k_dense_replace = self.read_cfg(int, "first_k_dense_replace", 3)
        self.routed_scaling_factor = self.read_cfg(float, "routed_scaling_factor", 2.5)

        # DSA indexer (Phase 3). Faithful to HF GlmMoeDsaIndexer: topk over ALL
        # causal positions (NO recent-token sink) and config-selected RoPE on the
        # first qk_rope_head_dim of each index head. GLM-5.2 sets
        # indexer_rope_interleave=true. Wired only when GLM_DSA_SPARSE=1 AND the
        # indexer tensors are present in the checkpoint; otherwise dense.
        self.index_n_heads = self.read_cfg(int, "index_n_heads", 0)
        self.index_head_dim = self.read_cfg(int, "index_head_dim", 0)
        self.index_topk = self.read_cfg(int, "index_topk", 0)
        self.index_topk_freq = self.read_cfg(int, "index_topk_freq", 1)
        self.index_skip_topk_offset = self.read_cfg(int, "index_skip_topk_offset", 0)
        self.indexer_rope_interleave = self.read_cfg(bool, "indexer_rope_interleave", False)
        self.indexer_types = self.read_cfg(list, "indexer_types", [])

        # MTP (multi-token prediction / NextN) draft head. The source checkpoint
        # packs the MTP layer as model.layers.<num_hidden_layers> (layer 78 for
        # GLM-5.2). When num_nextn_predict_layers == 0 the MTP component is
        # removed so existing non-MTP checkpoints load unchanged. The MTP model
        # is quantized separately (uncalibrated RTN at --mtp_bits) and patched in;
        # see GLM/MTP_Quant.md and Fable_handover F5.
        self.num_nextn_predict_layers = self.read_cfg(int, "num_nextn_predict_layers", 0)
        if self.num_nextn_predict_layers == 0:
            del self.model_classes["mtp"]


class GlmMoeDsaModel(Model):
    config_class = GlmMoeDsaConfig

    def __init__(
        self,
        config: GlmMoeDsaConfig,
        key_prefix: str = "model",
        **kwargs,
    ):
        super().__init__(config, **kwargs)

        self.modules += [
            Embedding(
                config = config,
                key = f"{key_prefix}.embed_tokens",
                vocab_size = config.vocab_size,
                hidden_size = config.hidden_size,
            )
        ]

        self.first_block_idx = len(self.modules)

        self.modules += [
            TransformerBlock(
                config = config,
                key = f"{key_prefix}.layers.{idx}",
                layer_idx = idx,
                attn_norm = RMSNorm(
                    config = config,
                    key = f"{key_prefix}.layers.{idx}.input_layernorm",
                    rms_norm_eps = config.rms_norm_eps,
                ),
                attn = MLA(
                    config = config,
                    key = f"{key_prefix}.layers.{idx}.self_attn",
                    layer_idx = idx,
                    hidden_size = config.hidden_size,
                    num_heads = config.num_q_heads,
                    qk_nope_head_dim = config.qk_nope_head_dim,
                    qk_rope_head_dim = config.qk_rope_head_dim,
                    v_head_dim = config.v_head_dim,
                    q_lora_rank = config.q_lora_rank,
                    kv_lora_rank = config.kv_lora_rank,
                    rms_norm_eps = config.rms_norm_eps,
                    rope_settings = config.rope_settings,
                    qmap = "block.attn",
                    out_dtype = torch.float,
                    select_hq_bits = 2,
                ),
                mlp_norm = RMSNorm(
                    config = config,
                    key = f"{key_prefix}.layers.{idx}.post_attention_layernorm",
                    rms_norm_eps = config.rms_norm_eps,
                ),
                mlp = (
                    GatedMLP(
                        config = config,
                        key = f"{key_prefix}.layers.{idx}.mlp",
                        hidden_size = config.hidden_size,
                        intermediate_size = config.intermediate_size,
                        key_up = "up_proj",
                        key_gate = "gate_proj",
                        key_down = "down_proj",
                        qmap = "block.mlp",
                        interm_dtype = torch.half,
                        out_dtype = torch.float,
                        select_hq_bits = 1,
                    )
                    if idx < config.first_k_dense_replace else
                    BlockSparseMLP(
                        config = config,
                        key = f"{key_prefix}.layers.{idx}.mlp",
                        hidden_size = config.hidden_size,
                        intermediate_size = config.moe_intermediate_size,
                        num_experts = config.num_experts,
                        num_experts_per_tok = config.num_experts_per_tok,
                        key_up = "experts.{expert_idx}.up_proj",
                        key_gate = "experts.{expert_idx}.gate_proj",
                        key_down = "experts.{expert_idx}.down_proj",
                        key_routing_gate = "gate",
                        key_e_score_bias = "gate.e_score_correction_bias",
                        qmap = "block.mlp",
                        interm_dtype = torch.half,
                        out_dtype = torch.float,
                        router_type = "dots",
                        routed_scaling_factor = config.routed_scaling_factor,
                        n_group = 1,
                        topk_group = 1,
                        shared_experts = GatedMLP(
                            config = config,
                            key = f"{key_prefix}.layers.{idx}.mlp.shared_experts",
                            hidden_size = config.hidden_size,
                            intermediate_size = config.moe_intermediate_size * config.num_shared_experts,
                            key_up = "up_proj",
                            key_gate = "gate_proj",
                            key_down = "down_proj",
                            qmap = "block.mlp",
                            interm_dtype = torch.half,
                            out_dtype = torch.float,
                            select_hq_bits = 2,
                        ),
                    )
                )
            )
            for idx in range(config.num_hidden_layers)
        ]

        self.last_kv_module_idx = len(self.modules) - 1

        # Register the DSA indexer on "full" layers that actually carry indexer
        # tensors in this checkpoint. Models without indexer weights (the Phase 1
        # minimodel, the 2.25 bpw quant) stay dense — registration is gated on
        # tensor presence so existing loads are unaffected.
        for idx in range(config.num_hidden_layers):
            if not (config.indexer_types and idx < len(config.indexer_types)
                    and config.indexer_types[idx] == "full"):
                continue
            # Detect an indexer wq_b weight in EITHER form: the BF16 source
            # stores `<key>.weight`, while an EXL3 quant stores `<key>.trellis`
            # (the per-tensor weight is sharded into suh/svh/mcg/trellis). The
            # `.weight`-only check is correct for the conversion source but
            # wrongly skipped the indexer on the quantized checkpoint at runtime.
            ik_base = f"{key_prefix}.layers.{idx}.self_attn.indexer.wq_b"
            if not (config.stc.has_tensor(ik_base + ".trellis")
                    or config.stc.has_tensor(ik_base + ".weight")):
                continue
            block = self.modules[self.first_block_idx + idx]
            self._register_glm_indexer(config, block.attn, f"{key_prefix}.layers.{idx}", idx)

        # Propagate model-level indexer facts onto every MLA layer (full layers
        # already have them from _register_glm_indexer; shared layers and the
        # layers of a no-indexer checkpoint do not). The b12x sparse-decode path
        # needs a fixed index width (index_topk) and to know whether sparse
        # selection is available at all (glm_indexer_present).
        indexer_present = any(
            getattr(self.modules[self.first_block_idx + idx].attn, "glm_indexer_wq_b", None) is not None
            for idx in range(config.num_hidden_layers))
        for idx in range(config.num_hidden_layers):
            attn = self.modules[self.first_block_idx + idx].attn
            attn.glm_indexer_present = indexer_present
            attn.glm_indexer_topk = config.index_topk
            attn.glm_indexer_topk_freq = config.index_topk_freq
            attn.glm_indexer_skip_topk_offset = config.index_skip_topk_offset

        head_alt_key = None
        if config.tie_word_embeddings and not self.config.stc.has_tensor("lm_head"):
            head_alt_key = f"{key_prefix}.embed_tokens"

        self.modules += [
            RMSNorm(
                config = config,
                key = f"{key_prefix}.norm",
                rms_norm_eps = config.rms_norm_eps,
                out_dtype = torch.half,
            ),
            Linear(
                config = config,
                key = "lm_head",
                qbits_key = "head_bits",
                alt_key = head_alt_key,
                in_features = config.hidden_size,
                out_features = config.vocab_size,
                qmap = "block",
                caps = {"logits_output": True},
            )
        ]

        self.logit_layer_idx = len(self.modules) - 1

        # Activate all experts during the H-capture pass in quantization.
        self.calibration_all_experts = True


    @staticmethod
    def _register_glm_indexer(config: GlmMoeDsaConfig, attn: MLA, layer_key: str, idx: int):
        """Attach the 5 GlmMoeDsaIndexer submodules + dims to an MLA module.

        Tensor keys mirror the HF source:
            {layer}.self_attn.indexer.{wq_b,wk,weights_proj}.weight
            {layer}.self_attn.indexer.k_norm.{weight,bias}   (LayerNorm, eps=1e-6)
        Only called when indexer.wq_b.weight is present in the checkpoint.
        qbits_key="indexer_bits" forwards to Step 2's separate-bitrate allocator;
        until then the converter raises on quant (Step 1 is BF16/HF-direct only)."""
        ik = f"{layer_key}.self_attn.indexer"
        wq_b = Linear(
            config, f"{ik}.wq_b",
            config.q_lora_rank, config.index_n_heads * config.index_head_dim,
            # wq_b consumes q_resid (q_lora_rank=2048); it CANNOT share a qmap
            # with wk/weights_proj (hidden_size=6144) -- shared qmaps share one
            # captured input Hessian and so require identical in_features.
            qmap = ik + ".wq_b_wts", qbits_key = "indexer_bits", select_hq_bits = 0, qgroup = ik,
        )
        wk = Linear(
            config, f"{ik}.wk",
            config.hidden_size, config.index_head_dim,
            qmap = ik + ".wts", qbits_key = "indexer_bits", select_hq_bits = 0, qgroup = ik,
        )
        weights_proj = Linear(
            config, f"{ik}.weights_proj",
            config.hidden_size, config.index_n_heads,
            # index_n_heads (32) < the Linear default pad_to (128): the EXL3
            # trellis/Hadamard needs the output dim divisible by had_dim, so we
            # keep the default 128-padding at quant time and strip to the real
            # n_heads outputs at runtime (see _glm_indexer_forward). Sharing the
            # `.wts` qmap with wk is fine: the shared input Hessian is keyed on
            # in_features (both 6144) and each linear keeps its own weight.
            qmap = ik + ".wts", qbits_key = "indexer_bits", select_hq_bits = 0, qgroup = ik,
        )
        k_norm = LayerNorm(config, f"{ik}.k_norm", layernorm_eps = 1e-6)
        attn.glm_indexer_wq_b = wq_b
        attn.glm_indexer_wk = wk
        attn.glm_indexer_weights_proj = weights_proj
        attn.glm_indexer_k_norm = k_norm
        attn.glm_indexer_n_heads = config.index_n_heads
        attn.glm_indexer_head_dim = config.index_head_dim
        attn.glm_indexer_rope_dim = config.qk_rope_head_dim
        attn.glm_indexer_topk = config.index_topk
        attn.glm_indexer_topk_freq = config.index_topk_freq
        attn.glm_indexer_skip_topk_offset = config.index_skip_topk_offset
        attn.glm_indexer_layer_idx = idx
        attn.glm_indexer_theta = config.rope_settings.rope_theta
        attn.glm_indexer_rope_interleave = config.indexer_rope_interleave
        attn.register_submodule(wq_b)
        attn.register_submodule(wk)
        attn.register_submodule(weights_proj)
        attn.register_submodule(k_norm)

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        input_ids = prepare_for_attn(input_ids, params)
        normalize_glm_target_verify_params(input_ids, params)
        return input_ids


    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        p = "[gMASK]<sop>"
        if system_prompt:
            p += f"<|system|>\n{system_prompt}"
        p += f"<|user|>\n{prompt}"
        p += f"<|assistant|>\n"
        return p
