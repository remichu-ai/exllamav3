from __future__ import annotations
from typing_extensions import override
import os
import torch
import weakref

from ..modules import (
    RMSNorm, Embedding, TransformerBlock, GatedMLP, Linear, BlockSparseMLP, MLA,
)
from ..modules.arch_specific.glm5_moe_dsa_mtp import GlmMoeDsaMTPInputLayer
from ..modules.attn import prepare_for_attn
from .glm_target_verify import normalize_glm_target_verify_params
from ..model.config import Config, no_default
from ..model.model import Model
from ..util.tensor import to2, g_tensor_cache

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .glm5_moe_dsa import GlmMoeDsaConfig, GlmMoeDsaModel


class GlmMoeDsaMTPModel(Model):
    """
    GLM-5.2 NextN / MTP (multi-token-prediction) draft head.

    The MTP layer is stored in the source checkpoint as ``model.layers.78``
    (one past the 78 regular blocks, indices 0-77). It carries:

      * input fusion: eh_proj (2H->H), enorm (embed norm), hnorm (hidden norm)
      * one regular transformer block: MLA self-attn + BlockSparseMLP (256
        routed experts + shared expert), input/post-attention layernorms
      * shared_head.norm: final RMSNorm before the (tied) lm_head

    At runtime the MTP layer drafts one token: it fuses the previous decoder
    hidden state with the embedding of the predicted token, runs one full
    MLA+MoE block, then applies shared_head.norm and the (shared) lm_head to
    produce draft logits. See ``GLM/MTP_Quant.md`` and Fable_handover F5.

    All linear weights use ``qbits_key="mtp_bits"`` so the converter assigns
    them the dedicated MTP bitrate (``--mtp_bits``, default 4) independently
    of the body. The layer is quantized uncalibrated (RTN): the converter
    hardcodes ``capture_H=None, state=None`` for the MTP path, which is fine
    because the main model always verifies the draft.
    """

    def __init__(
        self,
        config: GlmMoeDsaConfig,
        **kwargs
    ):
        super().__init__(config, **kwargs)

        # The MTP layer lives one past the body's num_hidden_layers. The
        # checkpoint stores it under "model.layers.<num_hidden_layers>.*".
        mtp_layer_idx = config.num_hidden_layers  # 78 for GLM-5.2
        layer_key = f"model.layers.{mtp_layer_idx}"
        mtp_bits = "mtp_bits"

        # 1. Input-fusion layer (eh_proj / enorm / hnorm). Keyed at the layer
        #    root so tensors resolve as model.layers.78.eh_proj etc.
        self.input_layer = GlmMoeDsaMTPInputLayer(
            config = config,
            key = layer_key,
            key_eh_proj = f"{layer_key}.eh_proj",
            key_enorm = f"{layer_key}.enorm",
            key_hnorm = f"{layer_key}.hnorm",
            hidden_size = config.hidden_size,
            rms_norm_eps = config.rms_norm_eps,
            out_dtype = torch.float,
            qbits_key = mtp_bits,
        )
        self.modules = [self.input_layer]

        self.first_block_idx = len(self.modules)
        self.attn_modules = []

        # 2. One transformer block reusing the body's MLA + BlockSparseMLP.
        #    Layer 78 is a MoE layer (idx >= first_k_dense_replace). The DSA
        #    indexer is registered below if the checkpoint carries it.
        attn = MLA(
            config = config,
            key = f"{layer_key}.self_attn",
            layer_idx = mtp_layer_idx,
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
            qbits_key = mtp_bits,
        )
        self.attn_modules.append(attn)

        self.modules.append(
            TransformerBlock(
                config = config,
                key = layer_key,
                layer_idx = mtp_layer_idx,
                attn_norm = RMSNorm(
                    config = config,
                    key = f"{layer_key}.input_layernorm",
                    rms_norm_eps = config.rms_norm_eps,
                ),
                attn = attn,
                mlp_norm = RMSNorm(
                    config = config,
                    key = f"{layer_key}.post_attention_layernorm",
                    rms_norm_eps = config.rms_norm_eps,
                ),
                mlp = BlockSparseMLP(
                    config = config,
                    key = f"{layer_key}.mlp",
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
                    qbits_key = mtp_bits,
                    shared_experts = GatedMLP(
                        config = config,
                        key = f"{layer_key}.mlp.shared_experts",
                        hidden_size = config.hidden_size,
                        intermediate_size = config.moe_intermediate_size * config.num_shared_experts,
                        key_up = "up_proj",
                        key_gate = "gate_proj",
                        key_down = "down_proj",
                        qmap = "block.mlp",
                        interm_dtype = torch.half,
                        out_dtype = torch.float,
                        select_hq_bits = 2,
                        qbits_key = mtp_bits,
                    ),
                ),
            )
        )

        self.last_kv_module_idx = len(self.modules) - 1

        # 3. Register the DSA indexer if layer 78 carries indexer tensors. The
        #    body's indexer_types list has only 78 entries (0-77), so there is
        #    no entry for layer 78; detect by tensor presence instead (same
        #    pattern as the body arch). The registration helper is a staticmethod
        #    on the body arch class; import it lazily to avoid a circular import
        #    (the body arch imports this MTP class at module load).
        ik_base = f"{layer_key}.self_attn.indexer.wq_b"
        if config.stc.has_tensor(ik_base + ".trellis") or \
           config.stc.has_tensor(ik_base + ".weight"):
            block = self.modules[self.first_block_idx]
            from .glm5_moe_dsa import GlmMoeDsaModel
            GlmMoeDsaModel._register_glm_indexer(
                config, block.attn, layer_key, mtp_layer_idx)
            # Indexer linears use indexer_bits by default in the body; for the
            # MTP draft head we want them at mtp_bits. Override after register.
            block.attn.glm_indexer_wq_b.qbits_key = mtp_bits
            block.attn.glm_indexer_wk.qbits_key = mtp_bits
            block.attn.glm_indexer_weights_proj.qbits_key = mtp_bits
            block.attn.glm_indexer_present = True
            block.attn.glm_indexer_topk = config.index_topk
            block.attn.glm_indexer_topk_freq = config.index_topk_freq
            block.attn.glm_indexer_skip_topk_offset = config.index_skip_topk_offset
        else:
            block = self.modules[self.first_block_idx]
            block.attn.glm_indexer_present = False
            block.attn.glm_indexer_topk = config.index_topk
            block.attn.glm_indexer_topk_freq = config.index_topk_freq
            block.attn.glm_indexer_skip_topk_offset = config.index_skip_topk_offset

        # 4. Final norm (shared_head.norm). The actual logits head for the MTP
        #    is tied to the main lm_head (no separate head tensor in the
        #    checkpoint — only shared_head.norm.weight exists; tie_word_embeddings
        #    is False and there is no shared_head.head). attach_to() borrows the
        #    target's lm_head for draft logits.
        self.final_norm = RMSNorm(
            config = config,
            key = f"{layer_key}.shared_head.norm",
            rms_norm_eps = config.rms_norm_eps,
            out_dtype = torch.half,
        )
        self.modules.append(self.final_norm)

        self.caps.update({
            "supports_tp": False,
            "attach_target": True,
            "mtp_draft": True,
            # GLM MTP is promoted to production via the draft-only-verify path
            # (iterate_mtp_draft_only_verify_gen): each draft is verified by a
            # sequential single-token target forward (seqlen==1, the
            # deterministic decode MoE reduce), never the generic
            # [current, draft...] seqlen>1 verifier window (which is unsafe for
            # GLM because MLA conflates seqlen>1 with prefill and the target
            # decode path is seqlen==1-only). The earlier force-reject guard was
            # protecting against the "draft-cache allocation blocker", which the
            # 2026-07-07 RESOLUTION reclassified as a misdiagnosis: the observed
            # first-token flips are the target PREFILL's own atomicAdd MoE
            # nondeterminism (accepted for production), not an MTP bug. Decode is
            # bit-exact deterministic given a fixed prefill state. See the
            # "GLM target prefill MoE nondeterminism is ACCEPTED for production"
            # section in AGENTS.md. mtp_force_reject remains available as an
            # explicit opt-in diagnostic (GLM_MTP_FORCE_REJECT=1).
            "mtp_force_reject": False,
            "default_draft_size": 1,
            "autosplit_load_fwd": False,
        })

        # Cross-references populated by attach_to()
        self.target_embed = None
        self.target_lm_head = None
        self.attached_model = None

        # Activate all experts during quant H-capture (matches body).
        self.calibration_all_experts = True


    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        # MTP takes the predicted-token id (not input_ids through Embedding
        # here — embedding is handled in the input layer's forward). But
        # prepare_for_attn still wires up flash-attn params.
        input_ids = prepare_for_attn(input_ids, params)
        normalize_glm_target_verify_params(input_ids, params)
        return input_ids


    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        raise NotImplementedError("MTP draft model does not have its own chat template")


    def attach_to(self, target):
        """
        Bind to the target (main) model: borrow embed_tokens + lm_head and tell
        the target to export its final hidden state.

        GLM-5.2's MTP consumes the trunk's post-final-norm hidden state (the
        residual stream the main lm_head reads), matching the vLLM reference
        which feeds ``previous_hidden_states`` (the main model's output hidden
        state) into hnorm.
        """
        self.input_layer.attached_model = weakref.ref(target)
        self.attached_model = weakref.ref(target)

        # Borrow the target's embedding (first Embedding module)
        target_embed = None
        for m in target.modules:
            if isinstance(m, Embedding):
                target_embed = m
                break
        assert target_embed is not None, "Could not locate target's Embedding module"
        self.target_embed = weakref.ref(target_embed)

        # Borrow the target's lm_head (last module, a Linear with logits_output)
        assert isinstance(target.modules[-1], Linear), \
            "Expected Linear lm_head as last target module"
        self.target_lm_head = weakref.ref(target.modules[-1])

        # Tell the target to export the hidden state produced by its final
        # RMSNorm (the one immediately before lm_head) so the MTP input layer
        # can read it via params["target_hidden"].
        target_norm = target.modules[target.logit_layer_idx - 1]
        assert isinstance(target_norm, RMSNorm), \
            "Expected target final RMSNorm immediately before lm_head"
        self.draft_verifier_params.update({
            "export_state_norm_keys": {target_norm.key},
        })


    def default_load_shape_dtype(self, chunk_size):
        return (1, 1), torch.long


    def default_load_params(self, max_chunk_size):
        return {}


    def sample_from_state(
        self,
        state: torch.Tensor,
        params: dict
    ) -> torch.Tensor:
        """
        Produce a draft token id from the MTP block's output hidden state by
        applying the (borrowed) target lm_head. Mirrors Qwen3.5 MTP.
        """
        target = self.attached_model()
        target_has_tp_producer = getattr(target, "tp_producer", None) is not None
        if not target.loaded_tp or not target_has_tp_producer:
            ll = target.logit_layer_idx
            lm = target.modules[ll]
            sample_params = params
            if os.environ.get("GLM_MTP_LMHEAD_RECONSTRUCT", "0") == "1":
                sample_params = dict(params)
                sample_params["reconstruct"] = True
            logits = lm.prepare_for_device(state, params)
            logits = lm.forward(logits, sample_params)
            if os.environ.get("GLM_MTP_LMHEAD_SYNC", "0") == "1":
                if logits.is_cuda:
                    torch.cuda.synchronize(logits.device)
                elif torch.cuda.is_available():
                    torch.cuda.synchronize()
            if os.environ.get("GLM_MTP_LMHEAD_DROP_GTC", "0") == "1":
                g_tensor_cache.drop_all()
            if os.environ.get("GLM_MTP_CPU_ARGMAX", "0") == "1":
                return torch.argmax(logits.detach().float().cpu(), dim = -1)
            return torch.argmax(logits, dim = -1)
        else:
            state = target.tp_producer.send(state)
            argmax = target.tp_dispatch_lm_head_argmax((state, {}))
            return argmax
