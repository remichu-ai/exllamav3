from __future__ import annotations
from typing_extensions import override
import torch

from ..module import no_p2p_copy
from ...model.config import Config
from ...model.model_tp_fn import mp_model_forward_embedding
from .. import Module, Linear, RMSNorm
from ...util.tensor import get_for_device, to2


class GlmMoeDsaMTPInputLayer(Module):
    """
    GLM-5.2 NextN/MTP input-fusion layer.

    Faithful to the HF/vLLM reference (vllm glm4_moe_lite_mtp.py,
    Glm4MoeLiteMultiTokenPredictorLayer.forward): the previous decoder hidden
    state and the embedding of the predicted token are each RMSNormed
    (hnorm / enorm respectively) then concatenated along the feature dim and
    projected back to hidden_size by eh_proj (a 2H->H linear):

        hidden = hnorm(prev_hidden)
        embed  = enorm(token_embed)
        x = eh_proj( cat([embed, hidden], dim=-1) )

    The (cat-then-project) order matches the reference exactly: embedding first,
    then hidden (so the 2*hidden_size input to eh_proj is [embed | hidden]).
    """

    def __init__(
        self,
        config: Config,
        key: str,
        key_eh_proj: str,
        key_enorm: str,
        key_hnorm: str,
        hidden_size: int,
        rms_norm_eps: float,
        out_dtype: torch.dtype | None = torch.float,
        qbits_key: str = "mtp_bits",
    ):
        super().__init__(config, key, None)
        self.module_name = "GlmMoeDsaMTPInputLayer"
        self.key = key
        self.hidden_size = hidden_size
        self.out_dtype = out_dtype

        # The two pre-projection RMSNorms (no constant bias — HF RMSNorm)
        self.hnorm = RMSNorm(
            config = config,
            key = key_hnorm,
            rms_norm_eps = rms_norm_eps,
            out_dtype = torch.half,
        )
        self.enorm = RMSNorm(
            config = config,
            key = key_enorm,
            rms_norm_eps = rms_norm_eps,
            out_dtype = torch.half,
        )

        # 2H -> H projection. pad_to=1 since hidden_size=6144 is already Hadamard-
        # compatible and eh_proj is a standalone linear (not part of a qgroup that
        # requires 128-alignment for shared Hessian capture).
        self.eh_proj = Linear(
            config = config,
            key = key_eh_proj,
            in_features = hidden_size * 2,
            out_features = hidden_size,
            qmap = key + ".eh_proj",
            out_dtype = out_dtype,
            pad_to = 1,
            qbits_key = qbits_key,
        )

        self.register_submodule(self.hnorm)
        self.register_submodule(self.enorm)
        self.register_submodule(self.eh_proj)

        # Populated by attach_to()
        self.attached_model = None

        self.caps.update({"x_cpu": True})


    def optimizer_targets(self):
        raise NotImplementedError()


    def prepare_for_device(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        return x


    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ):
        # x is the token id(s) of the predicted token; we embed it via the
        # target model's embedding (borrowed in attach_to).
        target_hidden = params.get("target_hidden")
        assert target_hidden is not None, \
            "GLM-5.2 MTP requires target_hidden (previous decoder hidden state)"

        # Norm the previous decoder hidden state
        y = get_for_device(params, "target_hidden", self.device)
        y = self.hnorm.forward(y, params)

        # Embed the predicted token id via the attached model's embedding
        target = self.attached_model()
        target_has_tp_producer = getattr(target, "tp_producer", None) is not None
        if not target.loaded_tp or not target_has_tp_producer:
            x = target.modules[0].forward(x, params, out_dtype = torch.half)
        else:
            x = target.tp_producer.send(x)
            x = target.tp_dispatch_master(mp_model_forward_embedding, (x, params))
            x = x.half()
        x = self.enorm.forward(x.to(self.device), params)

        # Concatenate [embed, hidden] then project (matches vLLM reference order)
        x = torch.cat((x.to(y.device), y), dim = -1)
        x = self.eh_proj.forward(x, params)
        return to2(x, out_dtype, self.out_dtype)


    def get_compile_sizes(self, stc):
        return (
            stc.get_tensor_sizes(self.eh_proj.key) +
            stc.get_tensor_sizes(self.enorm.key) +
            stc.get_tensor_sizes(self.hnorm.key)
        )


    def get_compile_tensors(self, stc):
        r = {}
        r.update(stc.get_tensors(self.eh_proj.key, allow_bf16 = True))
        r.update(stc.get_tensors(self.enorm.key, allow_bf16 = True))
        r.update(stc.get_tensors(self.hnorm.key, allow_bf16 = True))
        return r
