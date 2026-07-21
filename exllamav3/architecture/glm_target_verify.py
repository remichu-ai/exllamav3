from __future__ import annotations

import torch


GLM_TARGET_VERIFY_MODE = "target_verify"


def glm_target_verify_enabled(params: dict | None) -> bool:
    if not params:
        return False
    return params.get("glm_forward_mode") == GLM_TARGET_VERIFY_MODE


def _expand_verify_rows(base: torch.Tensor, seq_len: int) -> torch.Tensor:
    if base.dim() == 0:
        base = base.view(1)
    if base.dim() == 2:
        if base.shape[-1] != seq_len:
            raise ValueError(
                "GLM target_verify position/cache-loc tensor has wrong window "
                f"length ({base.shape[-1]} != {seq_len})"
            )
        return base
    if base.dim() != 1:
        raise ValueError(
            "GLM target_verify position/cache-loc tensor must be rank 1 or 2"
        )
    if seq_len == 1:
        return base.view(-1, 1)
    offsets = torch.arange(seq_len, dtype = base.dtype, device = base.device)
    return base.view(-1, 1) + offsets.view(1, -1)


def normalize_glm_target_verify_params(input_ids: torch.Tensor, params: dict) -> None:
    """Normalize and validate the narrow GLM target-verify forward contract."""
    mode = params.get("glm_forward_mode")
    legacy_verify = bool(params.get("glm_target_verify", False))
    if mode is None and legacy_verify:
        mode = GLM_TARGET_VERIFY_MODE
        params["glm_forward_mode"] = mode
    if mode is None:
        return
    if mode != GLM_TARGET_VERIFY_MODE:
        raise ValueError(f"Unsupported GLM forward mode: {mode!r}")

    if params.get("attn_mode") != "flash_attn":
        raise RuntimeError("GLM target_verify requires attn_mode='flash_attn'")
    for key in ("cache", "block_table", "cache_seqlens"):
        if key not in params or params[key] is None:
            raise RuntimeError(f"GLM target_verify requires params[{key!r}]")

    seq_len = int(input_ids.shape[-1])
    verify_tokens = params.get("glm_verify_num_tokens")
    if verify_tokens is None:
        verify_tokens = params.get("glm_target_verify_num_tokens", seq_len)
        params["glm_verify_num_tokens"] = verify_tokens
    verify_tokens = int(verify_tokens)
    if verify_tokens <= 0:
        raise ValueError("GLM target_verify requires glm_verify_num_tokens > 0")
    if verify_tokens != seq_len:
        raise ValueError(
            "GLM target_verify requires glm_verify_num_tokens to match the "
            f"input window length ({verify_tokens} != {seq_len})"
        )

    cache_seqlens = params["cache_seqlens"]
    if params.get("glm_verify_cache_locs") is None:
        params["glm_verify_cache_locs"] = _expand_verify_rows(cache_seqlens, seq_len)
    else:
        params["glm_verify_cache_locs"] = _expand_verify_rows(
            params["glm_verify_cache_locs"], seq_len
        )

    if params.get("glm_verify_positions") is None:
        position_ids = params.get("position_ids")
        if position_ids is not None:
            params["glm_verify_positions"] = _expand_verify_rows(position_ids, seq_len)
        else:
            positions = params.get("positions")
            if positions is None:
                positions = cache_seqlens
            params["glm_verify_positions"] = _expand_verify_rows(positions, seq_len)
    else:
        params["glm_verify_positions"] = _expand_verify_rows(
            params["glm_verify_positions"], seq_len
        )
    params.setdefault("glm_verify_allow_mask", None)
    params["glm_verify_num_tokens"] = verify_tokens
    params["glm_capture_hidden"] = True
    params["glm_target_verify"] = True
    params["glm_target_verify_num_tokens"] = verify_tokens
