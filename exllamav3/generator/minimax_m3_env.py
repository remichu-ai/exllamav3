from __future__ import annotations

import os


MINIMAX_M3_SPARSE_ATTENTION_ENV = "EXLLAMAV3_MINIMAX_M3_SPARSE_ATTENTION"
MINIMAX_M3_FORCE_LAST_BLOCK_ENV = "EXLLAMAV3_MINIMAX_M3_FORCE_LAST_BLOCK"

_MODE_ALIASES = {
    "prefill": "hybrid",
    "prefill_triton": "hybrid",
    "triton_prefill_dense_decode": "hybrid",
    "prefill_dense_match": "hybrid_exact",
    "hybrid_dense_match": "hybrid_exact",
    "kv_outer": "hybrid_kv_outer",
    "prefill_kv_outer": "hybrid_kv_outer",
    "kv_outer_prefill_dense_decode": "hybrid_kv_outer",
    "qtile": "hybrid_qtile",
    "prefill_qtile": "hybrid_qtile",
    "qtile_prefill_dense_decode": "hybrid_qtile",
    "reference": "ref",
    "torch": "ref",
    "auto": "triton",
    "true": "triton",
}

_SPARSE_MODES = {
    "triton",
    "hybrid",
    "hybrid_sparse_decode",
    "hybrid_exact",
    "hybrid_kv_outer",
    "hybrid_qtile",
    "ref",
}

_DENSE_MODES = {"dense", "off", "false", "none"}
_DEFAULT_MODES = {"", "default", "unset"}


def apply_minimax_m3_env_params(params: dict) -> dict:
    """Apply MiniMax-M3 sparse attention mode from environment to forward params.

    This is intentionally process-wide and only active when
    EXLLAMAV3_MINIMAX_M3_SPARSE_ATTENTION is set. It lets server wrappers that do
    not expose per-forward params, such as OpenAI-compatible backends, switch
    between the MiniMax-M3 modes used by local benchmarks.
    """

    force_last_block = os.environ.get(MINIMAX_M3_FORCE_LAST_BLOCK_ENV)
    if force_last_block is not None:
        force_last_block = force_last_block.strip().lower()
        if force_last_block in {"1", "true", "yes", "on"}:
            params["minimax_m3_force_last_block"] = True
        elif force_last_block in {"0", "false", "no", "off"}:
            params.pop("minimax_m3_force_last_block", None)
        else:
            raise ValueError(
                f"Unknown {MINIMAX_M3_FORCE_LAST_BLOCK_ENV}={force_last_block!r}. "
                "Use one of: 1,true,yes,on,0,false,no,off"
            )

    mode = os.environ.get(MINIMAX_M3_SPARSE_ATTENTION_ENV)
    if mode is None:
        return params

    mode = mode.strip().lower()
    mode = _MODE_ALIASES.get(mode, mode)

    if mode in _DEFAULT_MODES:
        return params

    if mode in _DENSE_MODES:
        params["minimax_m3_dense_attn"] = True
        params.pop("minimax_m3_sparse_attention", None)
        return params

    if mode == "index":
        params["minimax_m3_dense_attn"] = True
        params["minimax_m3_run_indexer"] = True
        return params

    if mode in _SPARSE_MODES:
        params["minimax_m3_sparse_attention"] = mode
        return params

    valid_modes = sorted(_DENSE_MODES | _DEFAULT_MODES | _SPARSE_MODES | {"index"} | set(_MODE_ALIASES))
    raise ValueError(
        f"Unknown {MINIMAX_M3_SPARSE_ATTENTION_ENV}={mode!r}. "
        f"Valid values: {', '.join(valid_modes)}"
    )
