"""MiniMax-M3 vision (multimodal) custom modules for ExLlamaV3.

These mirror the validated standalone reference in
``vision/reference_minimax_m3_vl.py``. They reuse ExLlamaV3's ``Linear`` /
``LayerNorm`` modules for weight loading + quant integration, but implement the
attention (3D RoPE), block residuals, projector and 2x2 patch-merge math
directly so the forward is byte-identical to the reference oracle.

The vision path runs once per prefill (it is not in the decode loop), so we
prefer correctness/clarity over kernel reuse here.
"""
from __future__ import annotations

from typing_extensions import override
import torch
import torch.nn.functional as F

from .. import Module, Linear, LayerNorm
from ...model import Config


def apply_vision_rope(q, k, cos, sin):
    """Partial NEOX-style 3D RoPE, matching vLLM's ``ApplyRotaryEmb``
    (is_neox_style=True, enable_fp32_compute=True) as used by the official
    MiniMax-M3 vision tower.

    q,k: [bsz, N, H, head_dim]; cos,sin: [N, half_rot_dim].
    Rotates only the first rot_dim = 2*half_rot_dim dims; the remaining
    head_dim - rot_dim dims pass through unchanged (partial RoPE).
    """
    rot_dim = 2 * cos.shape[-1]
    orig_q, orig_k = q.dtype, k.dtype
    q, k = q.float(), k.float()
    cos = cos[None, :, None, :].float()   # [1, N, 1, half_rot_dim]
    sin = sin[None, :, None, :].float()
    q1, q2 = q[..., :rot_dim].chunk(2, dim=-1)
    k1, k2 = k[..., :rot_dim].chunk(2, dim=-1)
    q_rot = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
    k_rot = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
    q_out = torch.cat([q_rot, q[..., rot_dim:]], dim=-1)
    k_out = torch.cat([k_rot, k[..., rot_dim:]], dim=-1)
    return q_out.to(orig_q), k_out.to(orig_k)


class MiniMaxM3VisionAttention(Module):
    """CLIP-style attention (q/k/v/out, all w/ bias) + 3D RoPE, full (non-causal)."""

    def __init__(
        self,
        config: Config,
        key: str,
        hidden_size: int,
        num_heads: int,
        qmap: str | None = None,
    ):
        super().__init__(config, key, qmap)
        self.module_name = "MiniMaxM3VisionAttention"
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = Linear(config, f"{key}.q_proj", hidden_size, hidden_size, qmap=qmap)
        self.k_proj = Linear(config, f"{key}.k_proj", hidden_size, hidden_size, qmap=qmap)
        self.v_proj = Linear(config, f"{key}.v_proj", hidden_size, hidden_size, qmap=qmap)
        self.out_proj = Linear(config, f"{key}.out_proj", hidden_size, hidden_size, qmap=qmap)
        for m in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            self.register_submodule(m)

    @override
    def weights_numel(self):
        return sum(m.weights_numel() for m in (self.q_proj, self.k_proj, self.v_proj, self.out_proj))

    @override
    def optimizer_targets(self):
        t = []
        for m in self.modules:
            t += m.optimizer_targets()
        return t

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype=None) -> torch.Tensor:
        bsz, N = x.shape[:2]
        H, hd = self.num_heads, self.head_dim
        q = self.q_proj.forward(x, params).view(bsz, N, H, hd)
        k = self.k_proj.forward(x, params).view(bsz, N, H, hd)
        v = self.v_proj.forward(x, params).view(bsz, N, H, hd)

        cos = params["vision_cos"].to(x.device)
        sin = params["vision_sin"].to(x.device)
        q, k = apply_vision_rope(q, k, cos, sin)

        # -> [bsz, H, N, hd]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)     # non-causal full attention
        out = out.transpose(1, 2).reshape(bsz, N, H * hd)
        return self.out_proj.forward(out, params)


class MiniMaxM3VisionBlock(Module):
    """CLIP pre-norm block: x = x + attn(ln1(x)); x = x + mlp(ln2(x))."""

    def __init__(
        self,
        config: Config,
        key: str,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        ln_eps: float,
        qmap: str | None = None,
    ):
        super().__init__(config, key, qmap)
        self.module_name = "MiniMaxM3VisionBlock"
        self.layer_norm1 = LayerNorm(config, f"{key}.layer_norm1", ln_eps)
        self.attn = MiniMaxM3VisionAttention(config, f"{key}.self_attn", hidden_size, num_heads, qmap=qmap)
        self.layer_norm2 = LayerNorm(config, f"{key}.layer_norm2", ln_eps)
        self.mlp_fc1 = Linear(config, f"{key}.mlp.fc1", hidden_size, intermediate_size, qmap=qmap)
        self.mlp_fc2 = Linear(config, f"{key}.mlp.fc2", intermediate_size, hidden_size, qmap=qmap)
        for m in (self.layer_norm1, self.attn, self.layer_norm2, self.mlp_fc1, self.mlp_fc2):
            self.register_submodule(m)

    @override
    def weights_numel(self):
        return sum(m.weights_numel() for m in (
            self.layer_norm1, self.attn, self.layer_norm2, self.mlp_fc1, self.mlp_fc2))

    @override
    def optimizer_targets(self):
        t = []
        for m in self.modules:
            t += m.optimizer_targets()
        return t

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype=None) -> torch.Tensor:
        h = self.layer_norm1.forward(x, params)
        x = x + self.attn.forward(h, params)
        h = self.layer_norm2.forward(x, params)
        h = self.mlp_fc1.forward(h, params)
        h = F.gelu(h)                                   # exact gelu (CLIP hidden_act="gelu")
        h = self.mlp_fc2.forward(h, params)
        return x + h


class MiniMaxM3Projector(Module):
    """multi_modal_projector: Linear(1280->6144) + exact gelu + Linear(6144->6144)."""

    def __init__(
        self,
        config: Config,
        key: str,
        in_features: int,
        out_features: int,
        qmap: str | None = None,
    ):
        super().__init__(config, key, qmap)
        self.module_name = "MiniMaxM3Projector"
        self.linear_1 = Linear(config, f"{key}.linear_1", in_features, out_features, qmap=qmap)
        self.linear_2 = Linear(config, f"{key}.linear_2", out_features, out_features, qmap=qmap)
        for m in (self.linear_1, self.linear_2):
            self.register_submodule(m)

    @override
    def weights_numel(self):
        return self.linear_1.weights_numel() + self.linear_2.weights_numel()

    @override
    def optimizer_targets(self):
        t = []
        for m in self.modules:
            t += m.optimizer_targets()
        return t

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype=None) -> torch.Tensor:
        x = self.linear_1.forward(x, params)
        x = F.gelu(x)
        return self.linear_2.forward(x, params)


class MiniMaxM3PatchMerger(Module):
    """patch_merge_mlp: 2x2 spatial reshape -> Linear(24576->6144) + gelu + Linear(6144->6144).

    Token order from preprocess is (t, h//m, w//m, mh, mw) flattened, so a plain
    reshape [bsz, t*h*w, d] -> [bsz, t*h*w//4, 4*d] groups each 2x2 block.
    """

    def __init__(
        self,
        config: Config,
        key: str,
        in_features: int,       # 6144 (pre-merge dim)
        out_features: int,      # 6144
        spatial_merge_size: int = 2,
        qmap: str | None = None,
    ):
        super().__init__(config, key, qmap)
        self.module_name = "MiniMaxM3PatchMerger"
        self.spatial_merge_size = spatial_merge_size
        self.m = spatial_merge_size ** 2
        merged_in = in_features * self.m           # 24576
        self.linear_1 = Linear(config, f"{key}.linear_1", merged_in, out_features, qmap=qmap)
        self.linear_2 = Linear(config, f"{key}.linear_2", out_features, out_features, qmap=qmap)
        for mod in (self.linear_1, self.linear_2):
            self.register_submodule(mod)

    @override
    def weights_numel(self):
        return self.linear_1.weights_numel() + self.linear_2.weights_numel()

    @override
    def optimizer_targets(self):
        t = []
        for mod in self.modules:
            t += mod.optimizer_targets()
        return t

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype=None) -> torch.Tensor:
        bsz, n, d = x.shape
        x = x.view(bsz, n // self.m, d * self.m)
        x = self.linear_1.forward(x, params)
        x = F.gelu(x)
        return self.linear_2.forward(x, params)
