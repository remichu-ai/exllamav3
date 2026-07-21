import os
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "GLM" / "run_3bpw_production.sh"


def resolve(length: int, *extra: str, env: dict[str, str] | None = None):
    proc = subprocess.run(
        ["bash", str(RUNNER), "--length", str(length), "--print-config", *extra],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    config = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            config[key] = value
    return proc, config


@pytest.mark.parametrize(
    ("length", "profile", "outer_graph", "chunk", "contiguous"),
    [
        (16384, "short_fast", "0", "2048", "0"),
        (32767, "short_fast", "0", "2048", "0"),
        (32768, "sparse_32k_fast", "0", "2048", "0"),
        (32769, "sparse_32k_fast", "0", "2048", "0"),
        (65535, "sparse_32k_fast", "0", "2048", "0"),
        (65536, "sparse_graph_exact_64k", "1", "2048", "0"),
        (65537, "q8_256k_fast", "1", "1024", "0"),
        (131072, "q8_256k_fast", "1", "1024", "0"),
        (256000, "q8_256k_fast", "1", "1024", "0"),
    ],
)
def test_profile_routing(length, profile, outer_graph, chunk, contiguous):
    proc, config = resolve(length)
    assert proc.returncode == 0, proc.stderr
    assert config["mode"] == "production"
    assert config["profile"] == profile
    assert config["outer_graph"] == outer_graph
    assert config["max_chunk"] == chunk
    assert config["contiguous_cache"] == contiguous
    assert config["prefill_pipeline"] == "1"
    assert config["coalesced_graph_state"] == "1"
    assert config["async_segment_stage"] == "1"
    assert config["cache_capacity"] == "256256"
    assert config["cache_quant"] == "Q8"
    assert config["cache_backend"] == "q8"
    assert config["env.GLM_MLA_CACHE_QUANT_BACKEND"] == "q8"
    assert config["env.GLM_MLA_SINGLE_SEQ_CONTIG_CACHE"] == "0"
    assert config["placement"].endswith("glm5_2_placement_8gpu_3p1_q8_256k_fast.yaml")
    assert config["layer_split"] == "25/23/7/5/5/5/5/3+epilog_cuda0"
    assert config["reserve"] == "0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25"
    assert config["model"].endswith("GLM-5.2-exl3-3.1bpw-idx6.0-mul1-hq8")


@pytest.mark.parametrize("length", ["0", "256001", "not-a-number"])
def test_unsupported_lengths_fail_closed(length):
    proc = subprocess.run(
        ["bash", str(RUNNER), "--length", length, "--print-config"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "ERROR:" in proc.stderr


def test_hostile_inherited_experiments_are_cleared():
    env = os.environ.copy()
    hostile = {
        "GLM_IDX_AMORTIZE": "99",
        "GLM_MTP_GENERIC_VERIFY": "1",
        "GLM_MTP_TV_EXTEND": "1",
        "GLM_MTP_TV_GRAPH": "1",
        "GLM_DECODE_SEGMENT_STATE_SHARED": "1",
        "GLM_DECODE_SEGMENT_GRAPH_DEBUG": "1",
        "EXL3_GEMV_BSZ1": "0",
    }
    env.update(hostile)
    proc, config = resolve(16384, env=env)
    assert proc.returncode == 0, proc.stderr
    assert config["cleared_inherited_glm_exl3"] == "1"
    assert config["env.EXL3_GEMV_BSZ1"] == "1"
    for name in hostile:
        if name != "EXL3_GEMV_BSZ1":
            assert f"env.{name}" not in config


def test_explicit_override_is_visibly_non_production():
    proc, config = resolve(
        16384,
        "--diagnostic-override",
        "GLM_DECODE_SEGMENT_GRAPH=1",
    )
    assert proc.returncode == 0, proc.stderr
    assert config["mode"] == "DIAGNOSTIC_UNVALIDATED"
    assert config["outer_graph"] == "1"
    assert config["env.GLM_DECODE_SEGMENT_GRAPH"] == "1"
