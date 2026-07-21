from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ...model.config import Config
from .. import Embedding, Linear, Module
from .dflash import DFlashInputLayer


@dataclass(frozen=True)
class DSparkDraftResult:
    tokens: torch.Tensor
    confidence: torch.Tensor
    lengths: torch.Tensor

    def __post_init__(self):
        if self.tokens.dtype != torch.long:
            raise TypeError("DSpark result tokens must have dtype torch.long")
        if self.confidence.dtype != torch.float32:
            raise TypeError("DSpark result confidence must have dtype torch.float32")
        if self.lengths.dtype != torch.int32:
            raise TypeError("DSpark result lengths must have dtype torch.int32")
        if self.tokens.ndim != 2 or self.tokens.shape != self.confidence.shape:
            raise ValueError("DSpark tokens and confidence must have matching [B, K] shape")
        if self.lengths.shape != (self.tokens.shape[0],):
            raise ValueError("DSpark lengths must have shape [B]")

    def to(self, device: torch.device | str) -> "DSparkDraftResult":
        return DSparkDraftResult(
            tokens=self.tokens.to(device=device),
            confidence=self.confidence.to(device=device),
            lengths=self.lengths.to(device=device),
        )


@dataclass(frozen=True)
class DSparkDepthPolicy:
    """Frozen cost curve used to choose a contiguous proposal prefix."""

    verifier_cost_ms: tuple[float, ...]
    baseline_cost_ms: float
    draft_cost_ms: float = 0.0
    safety_margin: float = 1.0

    def __post_init__(self):
        if not self.verifier_cost_ms:
            raise ValueError("verifier_cost_ms must contain at least one V(S) point")
        if any(cost <= 0 for cost in self.verifier_cost_ms):
            raise ValueError("verifier costs must be positive")
        if any(
            right < left
            for left, right in zip(
                self.verifier_cost_ms, self.verifier_cost_ms[1:]
            )
        ):
            raise ValueError("verifier costs must be nondecreasing")
        if self.baseline_cost_ms <= 0:
            raise ValueError("baseline_cost_ms must be positive")
        if self.draft_cost_ms < 0:
            raise ValueError("draft_cost_ms cannot be negative")
        if self.safety_margin < 1:
            raise ValueError("safety_margin must be at least 1")

    def select_lengths(self, confidence: torch.Tensor) -> torch.Tensor:
        if (
            confidence.ndim != 2
            or confidence.shape[1] != len(self.verifier_cost_ms)
        ):
            raise ValueError(
                "DSpark confidence width must match verifier_cost_ms"
            )
        if not torch.isfinite(confidence).all():
            raise ValueError("DSpark confidence must be finite")
        if ((confidence < 0) | (confidence > 1)).any():
            raise ValueError("DSpark confidence must be in [0, 1]")

        reach = confidence.float().cumprod(dim=-1)
        expected_emitted = 1.0 + reach.cumsum(dim=-1)
        costs = confidence.new_tensor(
            self.verifier_cost_ms, dtype=torch.float32
        ) + self.draft_cost_ms
        score = expected_emitted / costs

        # K=1 is always legal. Longer windows must also clear every marginal
        # value/cost check up to K using the recorded safety margin.
        legal = torch.ones_like(reach, dtype=torch.bool)
        verifier = confidence.new_tensor(
            self.verifier_cost_ms, dtype=torch.float32
        )
        if verifier.numel() > 1:
            marginal_cost = verifier[1:] - verifier[:-1]
            marginal_value = reach[:, 1:] * self.baseline_cost_ms
            extension_ok = marginal_value >= self.safety_margin * marginal_cost
            legal[:, 1:] = extension_ok.cumprod(dim=-1).bool()

        score = score.masked_fill(~legal, float("-inf"))
        return (score.argmax(dim=-1) + 1).to(torch.int32)


@dataclass(frozen=True)
class DSparkPolicyArtifact:
    """Provenance required before confidence can control verifier depth."""

    policy: DSparkDepthPolicy
    source_revision: str
    source_sha256: str
    target_model_hash: str
    code_commit: str
    calibration_metrics: tuple[tuple[str, float], ...]

    def __post_init__(self):
        for name in (
            "source_revision",
            "source_sha256",
            "target_model_hash",
            "code_commit",
        ):
            if not getattr(self, name):
                raise ValueError(f"DSpark policy artifact requires {name}")
        if not self.calibration_metrics:
            raise ValueError("DSpark policy artifact requires calibration metrics")


def sequential_dspark_greedy(
    block_hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    lm_head_weight: torch.Tensor,
    markov_w1_weight: torch.Tensor,
    markov_w2_weight: torch.Tensor,
    confidence_weight: torch.Tensor,
    confidence_bias: torch.Tensor,
    policy: DSparkDepthPolicy | None = None,
) -> DSparkDraftResult:
    """Sample a DSpark proposal block using the autoregressive recurrence."""
    if block_hidden.ndim != 3 or block_hidden.shape[1] < 2:
        raise ValueError("DSpark block_hidden must have shape [B, K+1, H]")
    batch, block_size, hidden_size = block_hidden.shape
    if anchor_token_ids.shape != (batch,) or anchor_token_ids.dtype != torch.long:
        raise ValueError("DSpark anchor_token_ids must be int64 with shape [B]")

    vocab_size, lm_hidden = lm_head_weight.shape
    if lm_hidden != hidden_size:
        raise ValueError("DSpark lm_head weight has the wrong hidden dimension")
    if markov_w1_weight.ndim != 2:
        raise ValueError("DSpark markov_w1 weight must have shape [V, R]")
    verifier_vocab, markov_rank = markov_w1_weight.shape
    if verifier_vocab != vocab_size:
        raise ValueError("DSpark requires identical target and draft vocabularies")
    if verifier_vocab <= int(anchor_token_ids.max().item()):
        raise ValueError("DSpark anchor token is outside the Markov vocabulary")
    if markov_w2_weight.shape != (vocab_size, markov_rank):
        raise ValueError("DSpark markov_w2 weight must have shape [V, R]")
    if confidence_weight.shape != (1, hidden_size + markov_rank):
        raise ValueError(
            "DSpark confidence weight must have shape [1, H + R]"
        )
    if confidence_bias.shape != (1,):
        raise ValueError("DSpark confidence bias must have shape [1]")

    proposal_hidden = block_hidden[:, 1:block_size]
    base_logits = F.linear(proposal_hidden.to(lm_head_weight.dtype), lm_head_weight)
    result, _ = _sequential_dspark_from_base_logits(
        proposal_hidden=proposal_hidden,
        anchor_token_ids=anchor_token_ids,
        base_logits=base_logits,
        markov_w1_weight=markov_w1_weight,
        markov_w2_weight=markov_w2_weight,
        confidence_weight=confidence_weight,
        confidence_bias=confidence_bias,
        policy=policy,
        return_debug=False,
    )
    return result


def _sequential_dspark_from_base_logits(
    proposal_hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    base_logits: torch.Tensor,
    markov_w1_weight: torch.Tensor,
    markov_w2_weight: torch.Tensor,
    confidence_weight: torch.Tensor,
    confidence_bias: torch.Tensor,
    policy: DSparkDepthPolicy | None,
    return_debug: bool,
) -> tuple[DSparkDraftResult, dict[str, torch.Tensor] | None]:
    batch, num_proposals, hidden_size = proposal_hidden.shape
    if num_proposals < 1:
        raise ValueError("DSpark proposal_hidden must contain at least one row")
    if base_logits.ndim != 3 or base_logits.shape[:2] != (
        batch,
        num_proposals,
    ):
        raise ValueError("DSpark base_logits must have shape [B, K, V]")
    vocab_size = base_logits.shape[-1]
    if anchor_token_ids.shape != (batch,) or anchor_token_ids.dtype != torch.long:
        raise ValueError("DSpark anchor_token_ids must be int64 with shape [B]")
    if anchor_token_ids.numel() and (
        int(anchor_token_ids.min().item()) < 0
        or int(anchor_token_ids.max().item()) >= vocab_size
    ):
        raise ValueError("DSpark anchor token is outside the Markov vocabulary")
    if markov_w1_weight.ndim != 2:
        raise ValueError("DSpark markov_w1 weight must have shape [V, R]")
    verifier_vocab, markov_rank = markov_w1_weight.shape
    if verifier_vocab != vocab_size:
        raise ValueError("DSpark requires identical target and draft vocabularies")
    if markov_w2_weight.shape != (vocab_size, markov_rank):
        raise ValueError("DSpark markov_w2 weight must have shape [V, R]")
    if confidence_weight.shape != (1, hidden_size + markov_rank):
        raise ValueError("DSpark confidence weight must have shape [1, H + R]")
    if confidence_bias.shape != (1,):
        raise ValueError("DSpark confidence bias must have shape [1]")

    prev = anchor_token_ids
    tokens = []
    confidence = []
    confidence_logits = []
    biased_logits = []

    for position in range(num_proposals):
        markov_embed = F.embedding(prev, markov_w1_weight)
        markov_bias = F.linear(
            markov_embed.to(markov_w2_weight.dtype), markov_w2_weight
        )
        logits = base_logits[:, position] + markov_bias.to(base_logits.dtype)
        proposal = logits.argmax(dim=-1)

        features = torch.cat(
            [
                proposal_hidden[:, position],
                markov_embed.to(proposal_hidden.dtype),
            ],
            dim=-1,
        )
        confidence_logit = F.linear(
            features.to(confidence_weight.dtype),
            confidence_weight,
            confidence_bias,
        ).squeeze(-1)

        tokens.append(proposal)
        confidence.append(torch.sigmoid(confidence_logit.float()))
        if return_debug:
            confidence_logits.append(confidence_logit.float())
            biased_logits.append(logits)
        prev = proposal

    tokens_tensor = torch.stack(tokens, dim=-1).long()
    confidence_tensor = torch.stack(confidence, dim=-1).float()
    if policy is None:
        lengths = torch.full(
            (batch,),
            num_proposals,
            dtype=torch.int32,
            device=tokens_tensor.device,
        )
    else:
        lengths = policy.select_lengths(confidence_tensor)

    result = DSparkDraftResult(tokens_tensor, confidence_tensor, lengths)
    if not return_debug:
        return result, None
    return result, {
        "base_logits": base_logits,
        "biased_logits": torch.stack(biased_logits, dim=1),
        "confidence_logits": torch.stack(confidence_logits, dim=1),
    }


class DSparkOutputHead(Module):
    """Checkpoint-owned DSpark lm-head, Markov recurrence, and confidence head."""

    _MARKOV_W1_KEY = "markov_head.markov_w1.weight"
    _MARKOV_W2_KEY = "markov_head.markov_w2.weight"
    _CONFIDENCE_WEIGHT_KEY = "confidence_head.proj.weight"
    _CONFIDENCE_BIAS_KEY = "confidence_head.proj.bias"

    def __init__(
        self,
        config: Config,
        hidden_size: int,
        vocab_size: int,
        markov_rank: int,
        block_size: int,
    ):
        super().__init__(config, "dspark_output", None)
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.markov_rank = markov_rank
        self.block_size = block_size

        # The raw BF16 reference keeps the source lm_head as BF16. A converted
        # artifact replaces only this tensor with the normal EXL3 Linear.
        self.lm_head = Linear(
            config=config,
            key="lm_head",
            in_features=hidden_size,
            out_features=vocab_size,
            qmap="dspark.lm_head",
            qbits_key="head_bits",
            pad_to=1,
        )
        self.register_submodule(self.lm_head)

        self.raw_lm_head_weight = None
        self.markov_w1_weight = None
        self.markov_w2_weight = None
        self.confidence_weight = None
        self.confidence_bias = None

    def optimizer_targets(self):
        return [self.lm_head.optimizer_targets()]

    def load(self, device: torch.device, **kwargs):
        self.device = device
        for_conversion = kwargs.pop("for_conversion", False)
        if for_conversion:
            # The raw runtime path deliberately keeps the checkpoint lm head
            # as BF16. Conversion must instead materialize the registered
            # LinearFP16 so the generic converter can replace it with EXL3.
            self.raw_lm_head_weight = None
            self.lm_head.load(device, **kwargs)
        elif self.config.stc.has_tensor("lm_head.weight"):
            self.raw_lm_head_weight = self.config.stc.get_tensor(
                "lm_head.weight",
                device,
                allow_bf16=True,
            )
        else:
            self.lm_head.load(device, **kwargs)

        self.markov_w1_weight = self.config.stc.get_tensor(
            self._MARKOV_W1_KEY,
            device,
            allow_bf16=True,
        )
        self.markov_w2_weight = self.config.stc.get_tensor(
            self._MARKOV_W2_KEY,
            device,
            allow_bf16=True,
        )
        self.confidence_weight = self.config.stc.get_tensor(
            self._CONFIDENCE_WEIGHT_KEY,
            device,
            allow_bf16=True,
        )
        self.confidence_bias = self.config.stc.get_tensor(
            self._CONFIDENCE_BIAS_KEY,
            device,
            allow_bf16=True,
        )
        self._validate_loaded_shapes()

    def _validate_loaded_shapes(self):
        if self.raw_lm_head_weight is not None and self.raw_lm_head_weight.shape != (
            self.vocab_size,
            self.hidden_size,
        ):
            raise ValueError("DSpark lm_head weight has the wrong shape")
        if self.markov_w1_weight.shape != (self.vocab_size, self.markov_rank):
            raise ValueError("DSpark markov_w1 weight has the wrong shape")
        if self.markov_w2_weight.shape != (self.vocab_size, self.markov_rank):
            raise ValueError("DSpark markov_w2 weight has the wrong shape")
        if self.confidence_weight.shape != (
            1,
            self.hidden_size + self.markov_rank,
        ):
            raise ValueError("DSpark confidence weight has the wrong shape")
        if self.confidence_bias.shape != (1,):
            raise ValueError("DSpark confidence bias has the wrong shape")

    def unload(self):
        self.device = None
        self.lm_head.unload()
        self.raw_lm_head_weight = None
        self.markov_w1_weight = None
        self.markov_w2_weight = None
        self.confidence_weight = None
        self.confidence_bias = None

    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return x

    def sample(
        self,
        block_hidden: torch.Tensor,
        anchor_token_ids: torch.Tensor,
        params: dict | None = None,
        policy: DSparkDepthPolicy | None = None,
        return_debug: bool = False,
    ) -> DSparkDraftResult | tuple[DSparkDraftResult, dict[str, torch.Tensor]]:
        if block_hidden.ndim != 3 or block_hidden.shape[1:] != (
            self.block_size,
            self.hidden_size,
        ):
            raise ValueError(
                "DSpark block_hidden must have shape [B, block_size, H]"
            )
        params = params or {}
        block_hidden = self.prepare_for_device(block_hidden, params)
        anchor_token_ids = anchor_token_ids.to(device=self.device, dtype=torch.long)
        proposal_hidden = block_hidden[:, 1:self.block_size]

        if self.raw_lm_head_weight is not None:
            base_logits = F.linear(
                proposal_hidden.to(self.raw_lm_head_weight.dtype),
                self.raw_lm_head_weight,
            )
        else:
            base_logits = self.lm_head.forward(proposal_hidden, params)

        result, debug = _sequential_dspark_from_base_logits(
            proposal_hidden=proposal_hidden,
            anchor_token_ids=anchor_token_ids,
            base_logits=base_logits,
            markov_w1_weight=self.markov_w1_weight,
            markov_w2_weight=self.markov_w2_weight,
            confidence_weight=self.confidence_weight,
            confidence_bias=self.confidence_bias,
            policy=policy,
            return_debug=return_debug,
        )
        if return_debug:
            assert debug is not None
            return result, debug
        return result

    def get_tensors(self):
        tensors = (
            {"lm_head.weight": self.raw_lm_head_weight}
            if self.raw_lm_head_weight is not None
            else self.lm_head.get_tensors()
        )
        tensors.update({
            self._MARKOV_W1_KEY: self.markov_w1_weight,
            self._MARKOV_W2_KEY: self.markov_w2_weight,
            self._CONFIDENCE_WEIGHT_KEY: self.confidence_weight,
            self._CONFIDENCE_BIAS_KEY: self.confidence_bias,
        })
        return tensors

    def weights_numel(self):
        return (
            self.vocab_size * self.hidden_size
            + 2 * self.vocab_size * self.markov_rank
            + self.hidden_size
            + self.markov_rank
            + 1
        )

    def get_compile_sizes(self, stc):
        return sum(
            (stc.get_tensor_sizes(prefix) for prefix in self._compile_prefixes()),
            [],
        )

    def get_compile_tensors(self, stc):
        tensors = {}
        for prefix in self._compile_prefixes():
            tensors.update(stc.get_tensors(prefix, allow_bf16=True))
        return tensors

    @classmethod
    def _compile_prefixes(cls):
        return (
            "lm_head",
            "markov_head.markov_w1",
            "markov_head.markov_w2",
            "confidence_head.proj",
        )


class DSparkInputLayer(DFlashInputLayer):
    """DFlash target-state projection with the checkpoint-owned token embedding."""

    def __init__(
        self,
        config: Config,
        hidden_size: int,
        target_state_size: int,
        vocab_size: int,
        mask_token_id: int,
        rms_norm_eps: float,
        block_size: int,
    ):
        super().__init__(
            config=config,
            key="fc",
            key_norm="hidden_norm",
            hidden_size=hidden_size,
            target_state_size=target_state_size,
            mask_token_id=mask_token_id,
            rms_norm_eps=rms_norm_eps,
            native_draft_len=block_size,
            qmap="target_hidden",
        )
        self.embedding = Embedding(
            config=config,
            key="embed_tokens",
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            out_dtype=torch.float,
        )
        self.register_submodule(self.embedding)

    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != 1 or x.dtype != torch.long:
            raise ValueError("DSpark drafting requires one int64 anchor token per batch row")
        params["dspark_anchor_token_ids"] = x[:, 0].detach().clone()
        masks = torch.full(
            (x.shape[0], self.native_draft_len - 1),
            self.mask_token_id,
            dtype=torch.long,
            device=x.device,
        )
        block_ids = torch.cat((x, masks), dim=-1)
        if block_ids.device != self.embedding.device:
            block_ids = block_ids.to(self.embedding.device)
        return self.embedding.forward(block_ids, params, out_dtype=out_dtype)

    def get_compile_sizes(self, stc):
        return sum(
            (
                stc.get_tensor_sizes(prefix)
                for prefix in ("fc", "hidden_norm", "embed_tokens")
            ),
            [],
        )

    def get_compile_tensors(self, stc):
        tensors = {}
        for prefix in ("fc", "hidden_norm", "embed_tokens"):
            tensors.update(stc.get_tensors(prefix, allow_bf16=True))
        return tensors
