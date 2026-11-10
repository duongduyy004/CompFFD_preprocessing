from compsynth_ff import progress
from compsynth_ff.cli import build_parser


def test_bar_writes_to_stderr(capsys):
    for _ in progress.bar(range(3), desc="demo", unit="x"):
        pass
    err = capsys.readouterr().err
    assert "demo" in err and "3/3" in err


def test_phase_message(capsys):
    progress.phase("select", "tính τ")
    assert "[select] tính τ" in capsys.readouterr().err


def test_disabled_prints_nothing(capsys, monkeypatch):
    monkeypatch.setattr(progress, "ENABLED", False)
    for _ in progress.bar(range(3), desc="demo"):
        pass
    progress.phase("select", "x")
    assert capsys.readouterr().err == ""


def test_cli_no_progress_flag():
    assert build_parser().parse_args(["select", "--config", "x.yaml", "--no-progress"]).no_progress
    assert not build_parser().parse_args(["select", "--config", "x.yaml"]).no_progress
