from __future__ import annotations

import os


# Name of the environment variable used to select the MiniMax-M3 sparse
# attention mode at runtime. This lets server wrappers that do not expose
# per-forward params (e.g. an OpenAI-compatible backend) switch modes without
# code changes. Unset / "dense" / "off" disables sparse attention.
MINIMAX_M3_SPARSE_ATTENTION_ENV = "EXLLAMAV3_MINIMAX_M3_SPARSE_ATTENTION"

# Values that resolve to the stable hybrid mode (sparse prefill + dense decode).
_HYBRID_ALIASES = {
    "hybrid",
    "prefill",
    "prefill_triton",
    "triton_prefill_dense_decode",
    "triton",
    "auto",
    "true",
}

# Values that explicitly disable sparse attention (use dense flash attention).
_DENSE_MODES = {
    "",
    "dense",
    "off",
    "false",
    "none",
    "default",
    "unset",
}


def apply_minimax_m3_env_params(params: dict) -> dict:
    """Apply the MiniMax-M3 sparse attention mode from the environment.

    Reads ``EXLLAMAV3_MINIMAX_M3_SPARSE_ATTENTION`` and, when set, writes the
    matching key into the forward ``params`` dict consumed by
    ``Attention.minimax_m3_sparse_attention_mode``. This is intentionally
    process-wide and a no-op when the variable is unset.

    Only the ``hybrid`` mode is supported here (sparse prefill + dense decode).
    """
    mode = os.environ.get(MINIMAX_M3_SPARSE_ATTENTION_ENV)
    if mode is None:
        return params

    mode = mode.strip().lower()

    if mode in _DENSE_MODES:
        params["minimax_m3_dense_attn"] = True
        params.pop("minimax_m3_sparse_attention", None)
        return params

    if mode in _HYBRID_ALIASES:
        params["minimax_m3_sparse_attention"] = "hybrid"
        return params

    valid = sorted(_DENSE_MODES | _HYBRID_ALIASES)
    raise ValueError(
        f"Unknown {MINIMAX_M3_SPARSE_ATTENTION_ENV}={mode!r}. "
        f"Valid values: {', '.join(valid)}"
    )
