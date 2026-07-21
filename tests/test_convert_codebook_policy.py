from exllamav3.conversion.convert_model import parser, prepare


def prepare_args(tmp_path, *extra_args):
    args = parser.parse_args(
        [
            "--in_dir",
            str(tmp_path / "input"),
            "--work_dir",
            str(tmp_path / "work"),
            "--out_dir",
            str(tmp_path / "output"),
            "--bits",
            "3.0",
            *extra_args,
        ]
    )
    prepared, _, ok, error = prepare(args)
    assert ok, error
    return prepared


def test_unspecified_codebook_resolves_to_mul1(tmp_path):
    prepared = prepare_args(tmp_path)
    assert prepared["codebook"] == "mul1"


def test_explicit_mcg_codebook_remains_supported(tmp_path):
    prepared = prepare_args(tmp_path, "--codebook", "mcg")
    assert prepared["codebook"] == "mcg"


def test_resume_preserves_recorded_codebook_unless_explicitly_overridden(
    tmp_path, capsys
):
    prepared = prepare_args(tmp_path, "--codebook", "mcg")
    assert prepared["codebook"] == "mcg"

    resume_args = parser.parse_args(
        ["--work_dir", str(tmp_path / "work"), "--resume"]
    )
    resumed, _, ok, error = prepare(resume_args)
    assert ok, error
    assert resumed["codebook"] == "mcg"
    assert "Overriding codebook" not in capsys.readouterr().out

    override_args = parser.parse_args(
        [
            "--work_dir",
            str(tmp_path / "work"),
            "--resume",
            "--codebook",
            "mul1",
        ]
    )
    overridden, _, ok, error = prepare(override_args)
    assert ok, error
    assert overridden["codebook"] == "mul1"
    assert "Overriding codebook from existing job" in capsys.readouterr().out
