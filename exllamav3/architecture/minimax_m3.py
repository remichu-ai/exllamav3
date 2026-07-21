from __future__ import annotations

from typing_extensions import override
import torch

from ..model.config import Config, no_default
from ..model.model import Model
from ..modules import RMSNorm, Embedding, TransformerBlock, Attention, BlockSparseMLP, GatedMLP, Linear, Conv, LayerNorm
from ..modules.attn import prepare_for_attn
from ..modules.arch_specific.minimax_m3_vl import (
    MiniMaxM3VisionBlock, MiniMaxM3Projector, MiniMaxM3PatchMerger,
)
from ..util.file import read_dict
from ..util.rope import RopeStyle
from ..tokenizer import Tokenizer, MMEmbedding


class MiniMaxM3Config(Config):
    arch_string = "MiniMaxM3SparseForConditionalGeneration"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        # Register the vision component only when the checkpoint actually carries
        # vision weights; text-only M3 checkpoints (MiniMaxM3SparseForCausalLM) do
        # not.
        has_vision = self._has_vision_tensors_static(directory)
        model_classes = {"text": MiniMaxM3Model}
        if has_vision:
            model_classes["vision"] = MiniMaxM3VisionModel

        super().__init__(
            directory,
            model_classes,
            **kwargs
        )

        self.text_config = self.config_dict.get("text_config", self.config_dict)

        # Vision sub-config (optional). Parsed lazily; self.vision stays None for
        # text-only configs so the text model is unaffected.
        self.vision = self._read_vision_config() if has_vision else None
        # Top-level multimodal ids for the tokenizer's hf_chat_template path
        # (which expects config.image_token_id / config.video_token_id).
        if has_vision:
            self.image_token_id = read_dict(self.config_dict, int, "image_token_index", 200025)
            self.video_token_id = read_dict(self.config_dict, int, "video_token_index", 200026)
        else:
            self.image_token_id = None
            self.video_token_id = None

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

    @staticmethod
    def _has_vision_tensors_static(directory: str) -> bool:
        """True if the checkpoint ships vision tower/projector/merge tensors."""
        import os, json
        idx_path = os.path.join(directory, "model.safetensors.index.json")
        if not os.path.exists(idx_path):
            return False
        try:
            with open(idx_path) as f:
                wm = json.load(f).get("weight_map", {})
        except Exception:
            return False
        return any(k.startswith(("vision_tower.", "multi_modal_projector.", "patch_merge_mlp."))
                   for k in wm)

    def _read_vision_config(self):
        from types import SimpleNamespace
        vc = self.config_dict.get("vision_config", {}) or {}
        comp = vc.get("img_token_compression_config", {}) or {}
        v = SimpleNamespace(
            hidden_size=read_dict(vc, int, "hidden_size", 1280),
            num_heads=read_dict(vc, int, "num_attention_heads", 16),
            num_layers=read_dict(vc, int, "num_hidden_layers", 32),
            intermediate_size=read_dict(vc, int, "intermediate_size", 5120),
            patch_size=read_dict(vc, int, "patch_size", 14),
            projection_dim=read_dict(vc, int, "projection_dim", 6144),
            layer_norm_eps=read_dict(vc, float, "layer_norm_eps", 1e-5),
            rope_theta=read_dict(vc, float, "rope_theta", 10000.0),
            temporal_patch_size=read_dict(comp, int, "temporal_patch_size", 2),
            spatial_merge_size=read_dict(comp, int, "spatial_merge_size", 2),
            num_channels=read_dict(vc, int, "num_channels", 3),
        )
        v.head_dim = v.hidden_size // v.num_heads
        # Preprocessing constants (preprocessor_config.json + image_processor.py)
        import os, json
        prep = {}
        prep_path = os.path.join(self.directory, "preprocessor_config.json")
        if os.path.exists(prep_path):
            with open(prep_path) as f:
                prep = json.load(f)
        v.image_mean = prep.get("image_mean", [0.48145466, 0.4578275, 0.40821073])
        v.image_std = prep.get("image_std", [0.26862954, 0.26130258, 0.27577711])
        v.max_pixels = 451584  # 672*672, image_processor.py default
        # Top-level VL ids
        v.image_token_index = read_dict(self.config_dict, int, "image_token_index", 200025)
        v.video_token_index = read_dict(self.config_dict, int, "video_token_index", 200026)
        v.image_seq_length = read_dict(self.config_dict, int, "image_seq_length", 576)
        return v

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


# ---------------------------------------------------------------------------
# Vision (multimodal) component
# ---------------------------------------------------------------------------
#
# MiniMax-M3 vision path. See MINIMAX_M3_VISION_IMPLEMENTATION_PLAN.md and the
# standalone oracle at vision/reference_minimax_m3_vl.py.
#
# Pipeline: Conv3D patch-embed -> 32 CLIP pre-norm blocks (LayerNorm eps=1e-5 +
# bias, q/k/v/out w/ bias, 3D RoPE, MLP gelu) -> pre_layrnorm ->
# multi_modal_projector (1280->6144 gelu->6144) -> patch_merge_mlp (2x2 spatial:
# 24576->6144 gelu->6144) -> text-dim image embeddings.
#
# 3D RoPE = Qwen2-VL vision rotary (M3 vision dims 1280/16 -> head_dim 80
# exactly match Qwen2.5-VL's tower). This is the highest-risk unverified piece:
# no public M3-VL reference exists; it is validated against the standalone
# reference oracle, not against an external backend.


class MiniMaxM3VisionModel(Model):
    config_class = MiniMaxM3Config

    @staticmethod
    @override
    def get_additional_compiled_tensors(config: MiniMaxM3Config) -> set:
        tensors = config.stc.list_tensors(prefix="vision_tower.")
        tensors |= config.stc.list_tensors(prefix="multi_modal_projector.")
        tensors |= config.stc.list_tensors(prefix="patch_merge_mlp.")
        return tensors

    def __init__(
        self,
        config: MiniMaxM3Config,
        key_prefix: str = "vision_tower.vision_model",
        **kwargs,
    ):
        super().__init__(config, **kwargs)
        self.config = config
        self.caps.update({"image_input": True})
        v = config.vision

        enc = f"{key_prefix}.encoder"
        self.modules += [
            Conv(
                config=config,
                key=f"{key_prefix}.embeddings.patch_embedding",
                in_channels=v.num_channels,
                out_channels=v.hidden_size,
                kernel_size=(v.temporal_patch_size, v.patch_size, v.patch_size),
                flat=True,
                out_dtype=torch.half,
            ),
            # CLIP convention (matches vLLM MiniMaxVLVisionTransformer): pre_layrnorm
            # normalizes the patch embeddings BEFORE the encoder, not after.
            LayerNorm(
                config=config,
                key=f"{key_prefix}.pre_layrnorm",
                layernorm_eps=v.layer_norm_eps,
            ),
        ]

        for idx in range(v.num_layers):
            self.modules += [
                MiniMaxM3VisionBlock(
                    config=config,
                    key=f"{enc}.layers.{idx}",
                    hidden_size=v.hidden_size,
                    num_heads=v.num_heads,
                    intermediate_size=v.intermediate_size,
                    ln_eps=v.layer_norm_eps,
                    qmap="block.attn",
                )
            ]

        # No post-layernorm: the released checkpoint ships none
        # (vision_feature_select_strategy="full", vision_feature_layer=-1).
        self.modules += [
            MiniMaxM3Projector(
                config=config,
                key="multi_modal_projector",
                in_features=v.hidden_size,
                out_features=v.projection_dim,
                qmap="block",
            ),
            MiniMaxM3PatchMerger(
                config=config,
                key="patch_merge_mlp",
                in_features=v.projection_dim,
                out_features=v.projection_dim,
                spatial_merge_size=v.spatial_merge_size,
                qmap="block",
            ),
        ]

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        return input_ids

    # -- autosplit load support: the dummy forward needs a 3D Conv input + the
    #    vision cos/sin for the attention blocks.
    def _default_grid_thw(self):
        v = self.config.vision
        hw = 672 // v.patch_size          # 48 -> matches image_seq_length default
        return (1, hw, hw)

    @override
    def default_load_shape_dtype(self, chunk_size):
        v = self.config.vision
        t, h, w = self._default_grid_thw()
        n = t * h * w                    # e.g. 2304
        dim = v.num_channels * v.temporal_patch_size * v.patch_size * v.patch_size  # 1176
        return ((1, n, dim), torch.half)

    @override
    def default_load_params(self, max_chunk_size):
        cos, sin = self._vision_rotary([self._default_grid_thw()])
        return {"vision_cos": cos, "vision_sin": sin, "causal": False}

    # -- preprocessing + 3D RoPE (ported from image_processor.py + Qwen2-VL) -----

    @staticmethod
    def _smart_resize(height, width, factor, min_pixels, max_pixels):
        import math
        h_bar = max(factor, round(height / factor) * factor)
        w_bar = max(factor, round(width / factor) * factor)
        if h_bar * w_bar > max_pixels:
            beta = math.sqrt((height * width) / max_pixels)
            h_bar = math.floor(height / beta / factor) * factor
            w_bar = math.floor(width / beta / factor) * factor
        elif h_bar * w_bar < min_pixels:
            beta = math.sqrt(min_pixels / (height * width))
            h_bar = math.ceil(height * beta / factor) * factor
            w_bar = math.ceil(width * beta / factor) * factor
        return h_bar, w_bar

    def preprocess(self, image):
        """PIL Image -> (pixel_values [1, N, 1176] half, grid_thw=(t,h,w))."""
        import numpy as np
        from PIL import Image
        v = self.config.vision
        image = image.convert("RGB")
        old_w, old_h = image.size
        factor = v.patch_size * v.spatial_merge_size
        new_h, new_w = self._smart_resize(old_h, old_w, factor, 4 * 28 * 28, v.max_pixels)
        if (old_h, old_w) != (new_h, new_w):
            image = image.resize((new_w, new_h), Image.Resampling.BICUBIC)

        arr = np.array(image).astype(np.float32)
        arr = arr * (1 / 255.0)
        arr = (arr - np.array(v.image_mean)) / np.array(v.image_std)
        patches = torch.from_numpy(arr.transpose(2, 0, 1)[None])  # [1, 3, h, w]

        tp = v.temporal_patch_size
        ps = v.patch_size
        m = v.spatial_merge_size
        if patches.shape[0] % tp != 0:
            reps = tp - (patches.shape[0] % tp)
            patches = torch.cat([patches, patches[-1:].repeat(reps, 1, 1, 1)], dim=0)
        c = patches.shape[1]
        grid_t = patches.shape[0] // tp
        grid_h = new_h // ps
        grid_w = new_w // ps
        patches = patches.view(grid_t, tp, c, grid_h // m, m, ps, grid_w // m, m, ps)
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        flat = patches.reshape(grid_t * grid_h * grid_w, c * tp * ps * ps)
        return flat.half().unsqueeze(0), (grid_t, grid_h, grid_w)

    def _vision_rotary(self, grid_thw_list):
        """3D RoPE cos/sin [N, half_rot_dim], MiniMax-M3 / vLLM reference convention.

        Faithfully mirrors vLLM's ``MiniMaxVLVisionTransformer._get_3d_rope_embed``
        (``vllm/models/minimax_m3/common/vision_tower.py``), which faithfully mirrors
        the official MiniMax reference:
          - rope_dims = 2*(head_dim//2); split evenly across t/h/w axes
            (axis_dim = int(2*((rope_dims//3)//2)) = 26 for head_dim 80);
          - three separate inv_freq, each with divisor = its own axis_dim;
          - 3D positions: t = frame index, h/w = spatial-merge permuted grid coords;
          - partial rotation: rot_dim = 3*axis_dim (78) <= head_dim (80), so the
            last head_dim - rot_dim dims pass through unchanged (handled in
            apply_vision_rope). cos/sin therefore have shape [N, rot_dim//2].
        """
        v = self.config.vision
        head_dim = v.head_dim
        rope_dims = 2 * (head_dim // 2)
        axis_dim = int(2 * ((rope_dims // 3) // 2))      # 26 for head_dim = 80
        ms = v.spatial_merge_size
        rope_theta = v.rope_theta

        idx = torch.arange(0, axis_dim, 2, dtype=torch.float)
        inv_freq_t = 1.0 / (rope_theta ** (idx / axis_dim))
        inv_freq_h = 1.0 / (rope_theta ** (idx / axis_dim))
        inv_freq_w = 1.0 / (rope_theta ** (idx / axis_dim))

        freqs_list = []
        for (t, h, w) in grid_thw_list:
            t, h, w = int(t), int(h), int(w)
            tokens_per_frame = h * w
            tpos = torch.arange(t).unsqueeze(1).expand(-1, tokens_per_frame).flatten()
            hpos = (torch.arange(h).unsqueeze(1).expand(-1, w)
                    .reshape(h // ms, ms, w // ms, ms).transpose(1, 2)
                    .unsqueeze(0).expand(t, -1, -1, -1, -1).flatten())
            wpos = (torch.arange(w).unsqueeze(0).expand(h, -1)
                    .reshape(h // ms, ms, w // ms, ms).transpose(1, 2)
                    .unsqueeze(0).expand(t, -1, -1, -1, -1).flatten())
            freqs_t = torch.outer(torch.arange(max(t, 1), dtype=torch.float), inv_freq_t)[tpos]
            freqs_h = torch.outer(torch.arange(max(h, w), dtype=torch.float), inv_freq_h)[hpos]
            freqs_w = torch.outer(torch.arange(max(h, w), dtype=torch.float), inv_freq_w)[wpos]
            freqs_list.append(torch.cat([freqs_t, freqs_h, freqs_w], dim=-1))
        freqs = torch.cat(freqs_list, dim=0)
        return freqs.cos(), freqs.sin()

    # -- public API ------------------------------------------------------------

    def get_image_embeddings(self, tokenizer, image, text_alias=None):
        v = self.config.vision
        if isinstance(image, list):
            assert text_alias is None, "Cannot apply single alias to list of images"
            return [self.get_image_embeddings(tokenizer, i) for i in image]

        pixel_values, grid_thw = self.preprocess(image)
        cos, sin = self._vision_rotary([grid_thw])
        device = next((m.device for m in self.modules if m.device is not None), torch.device("cpu"))
        params = {"vision_cos": cos.to(device), "vision_sin": sin.to(device), "causal": False}
        embedding_tensor = self.forward(pixel_values.to(device), params=params).cpu()
        # forward returns [1, N_merged, 6144]; squeeze batch
        embedding_tensor = embedding_tensor[0]

        num_emb = embedding_tensor.shape[0]
        id_start = tokenizer.single_id("]<]start of image[>[") if tokenizer else v.image_token_index
        id_end = tokenizer.single_id("]<]end of image[>[") if tokenizer else v.image_token_index
        token_string = torch.tensor(
            [[id_start] + [-1] * num_emb + [id_end]], dtype=torch.long)

        mme = MMEmbedding(
            embeddings=embedding_tensor,
            text_alias=text_alias,
            token_string=token_string,
            grid_thw=grid_thw,
        )
        mme.metadata.update({
            "original_size": image.size,
            "model_architecture": self.config.architecture,
            "grid_thw": grid_thw,
        })
        return mme

