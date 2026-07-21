from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path

import torch


ORACLE_SCHEMA_VERSION = 1
_LOGGED_ROOTS: set[str] = set()


def _positive_env(name: str, default: int) -> int:
    value = int(os.environ.get(name, str(default)))
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _atomic_torch_save(payload: dict, path: Path) -> None:
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def _write_manifest(root: Path, full_score_every: int) -> None:
    path = root / "manifest.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if existing.get("pid") != os.getpid():
            raise RuntimeError(
                f"GLM indexer oracle directory belongs to pid "
                f"{existing.get('pid')}: {root}. Use a fresh "
                "GLM_IDX_TOPK_ORACLE_DIR for each process."
            )
        return
    payload = {
        "schema_version": ORACLE_SCHEMA_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "pid": os.getpid(),
        "full_score_every": full_score_every,
        "backend_policy": "exl",
        "description": (
            "Per-token GLM full-indexer selections copied after eager execution "
            "or CUDA segment-graph replay. Every record contains an online "
            "torch.topk reference; periodic records also contain the full score row."
        ),
    }
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n")
    try:
        os.link(temp, path)
    except FileExistsError:
        pass
    finally:
        temp.unlink(missing_ok=True)


def capture_glm_idx_topk_oracle(
    fwd_modules: list,
    token_position: int,
    capture_kind: str,
) -> int:
    """Persist exact GLM indexer selection evidence after a decode forward.

    This function intentionally runs outside CUDA graph capture. The selected
    indices and score buffer are graph-owned fixed-address tensors; reading them
    here proves what the completed replay produced for the current token.
    """
    root_env = os.environ.get("GLM_IDX_TOPK_ORACLE_DIR")
    if not root_env:
        return 0
    root = Path(root_env).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    full_score_every = _positive_env("GLM_IDX_TOPK_ORACLE_FULL_SCORE_EVERY", 1)
    _write_manifest(root, full_score_every)
    root_key = str(root)
    if root_key not in _LOGGED_ROOTS:
        print(
            f"[GLM-IDX-ORACLE] enabled dir={root} "
            f"full_score_every={full_score_every}",
            flush=True,
        )
        _LOGGED_ROOTS.add(root_key)

    saved = 0
    for module_info in fwd_modules:
        module = module_info[0] if isinstance(module_info, tuple) else module_info
        attn = getattr(module, "attn", None)
        if attn is None or getattr(attn, "glm_indexer_wq_b", None) is None:
            continue
        scores = getattr(attn, "_idx_score_out", None)
        candidate = getattr(attn, "_idx_topk_out", None)
        if scores is None or candidate is None:
            continue
        if scores.ndim != 1 or candidate.ndim != 2 or candidate.shape[0] != 1:
            raise RuntimeError(
                "GLM indexer oracle only supports decode rows=1, got "
                f"scores={tuple(scores.shape)} candidate={tuple(candidate.shape)}"
            )

        layer_idx = int(attn.layer_idx)
        path = root / f"token_{token_position:09d}_layer_{layer_idx:03d}.pt"
        if path.exists():
            raise RuntimeError(
                f"GLM indexer oracle record already exists: {path}. "
                "Use a fresh GLM_IDX_TOPK_ORACLE_DIR for each run."
            )

        with torch.cuda.device(scores.device) if scores.is_cuda else torch.no_grad():
            score_row = scores.reshape(1, -1)
            k = int(candidate.shape[1])
            if k <= 0 or k > score_row.shape[1]:
                raise RuntimeError(
                    f"invalid GLM indexer oracle k={k} for width={score_row.shape[1]}"
                )
            reference_values, reference_indices = score_row.topk(k, dim=-1, sorted=True)
            candidate_long = candidate.long()
            candidate_in_bounds = bool(
                ((candidate_long >= 0) & (candidate_long < score_row.shape[1])).all().item()
            )
            safe_candidate = candidate_long.clamp(0, score_row.shape[1] - 1)
            candidate_values = score_row.gather(1, safe_candidate)

            live_device_tensor = getattr(attn, "_idx_score_tdev", None)
            live_length_device = (
                int(live_device_tensor.detach().cpu().item())
                if live_device_tensor is not None
                else None
            )
            record = {
                "schema_version": ORACLE_SCHEMA_VERSION,
                "token_position": token_position,
                "live_length_host": token_position + 1,
                "live_length_device": live_length_device,
                "layer": layer_idx,
                "device": str(scores.device),
                "capture_kind": capture_kind,
                "backend_policy": "exl",
                "resolved_backends": ["exl"],
                "score_width": int(score_row.shape[1]),
                "k": k,
                "candidate_in_bounds": candidate_in_bounds,
                "candidate_indices": candidate.detach().cpu(),
                "candidate_values": candidate_values.detach().cpu(),
                "reference_indices": reference_indices.to(torch.int32).detach().cpu(),
                "reference_values": reference_values.detach().cpu(),
            }
            if token_position % full_score_every == 0:
                record["full_scores"] = score_row.detach().cpu()

        _atomic_torch_save(record, path)
        saved += 1
    return saved
