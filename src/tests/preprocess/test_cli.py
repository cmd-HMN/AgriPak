import subprocess
import sys
from pathlib import Path

from src.preprocess.cli import main as prep_cli_main


def test_preprocess_cli_commands(tmp_path: Path, prep_csv_path: Path) -> None:
    log = ["--log-dir", str(tmp_path / "log")]
    assert prep_cli_main(["transform", "--input", str(prep_csv_path), "--output", str(tmp_path / "feat_out"), *log]) == 0
    for cmd in ("encode", "scale", "select", "evaluate"):
        assert prep_cli_main([cmd, "--input", str(prep_csv_path), *log]) == 0
    assert prep_cli_main(["plot", "--input", str(prep_csv_path), "--assets", str(tmp_path / "plots"), *log]) == 0
    assert (
        prep_cli_main(
            [
                "report",
                "--input",
                str(prep_csv_path),
                "--output",
                str(tmp_path / "rep"),
                "--assets",
                str(tmp_path / "rep_assets"),
                *log,
            ]
        )
        == 0
    )
    assert (
        prep_cli_main(
            [
                "run",
                "--input",
                str(prep_csv_path),
                "--output",
                str(tmp_path / "all_out"),
                "--assets",
                str(tmp_path / "all_assets"),
                *log,
            ]
        )
        == 0
    )
    help_proc = subprocess.run(
        [sys.executable, "-m", "src.preprocess", "help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0


def test_preprocess_cli_exit_codes_and_debug(
    tmp_path: Path, prep_csv_path: Path
) -> None:
    log = ["--log-dir", str(tmp_path / "log")]
    assert prep_cli_main(["unknown_cmd", *log]) == 2
    assert (
        prep_cli_main(
            ["transform", "--input", str(tmp_path / "missing.csv"), "--output", str(tmp_path / "o"), *log]
        )
        == 3
    )
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    assert (
        prep_cli_main(
            ["transform", "--input", str(empty), "--output", str(tmp_path / "o2"), *log]
        )
        == 4
    )
    assert (
        prep_cli_main(
            [
                "encode",
                "--input",
                str(prep_csv_path),
                "--output",
                str(tmp_path / "o3"),
                "--encode-method",
                "bad",
                *log,
            ]
        )
        == 9
    )
    assert (
        prep_cli_main(
            [
                "--debug",
                "transform",
                "--input",
                str(tmp_path / "missing.csv"),
                "--output",
                str(tmp_path / "o4"),
                *log,
            ]
        )
        == 3
    )
