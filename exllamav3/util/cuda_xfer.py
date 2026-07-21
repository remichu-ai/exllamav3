from __future__ import annotations

import os


_FALSE_VALUES = {"", "0", "false", "no", "off", "none"}


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() not in _FALSE_VALUES


def _parse_cuda_pairs(value: str) -> set[tuple[int, int]]:
    pairs = set()
    for item in value.replace(";", ",").split(","):
        item = item.strip()
        if not item or item.lower() in _FALSE_VALUES:
            continue
        if "->" in item:
            src, dst = item.split("->", 1)
        elif ":" in item:
            src, dst = item.split(":", 1)
        else:
            raise ValueError(
                "CUDA transfer pair entries must be formatted as 'src->dst' or 'src:dst', "
                f"got {item!r}"
            )
        pairs.add((int(src.strip()), int(dst.strip())))
    return pairs


def should_cpu_bounce_cuda_pair(
    src_idx: int,
    dst_idx: int,
    *,
    force_env: str | None = None,
    pairs_env: str | None = None,
    default_pairs: str = "1->2",
) -> bool:
    """Return True when a logical cuda:src->cuda:dst transfer should avoid P2P.

    ``force_env`` preserves older global diagnostic switches such as
    ``GLM_HIDDEN_XFER_CPU_BOUNCE=1``. Pair envs allow the completed-rig bad peer
    path to be handled without slowing every inter-GPU transfer. Set the pair
    env or ``GLM_BAD_P2P_CPU_BOUNCE_PAIRS`` to ``0`` to disable the default.
    """
    if force_env is not None and _env_flag(force_env):
        return True

    if pairs_env is not None and pairs_env in os.environ:
        pair_spec = os.environ[pairs_env]
    elif "GLM_BAD_P2P_CPU_BOUNCE_PAIRS" in os.environ:
        pair_spec = os.environ["GLM_BAD_P2P_CPU_BOUNCE_PAIRS"]
    else:
        pair_spec = default_pairs

    return (int(src_idx), int(dst_idx)) in _parse_cuda_pairs(pair_spec)
