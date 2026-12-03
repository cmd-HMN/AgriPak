import subprocess
import sys
from pathlib import Path

from src.data.cli import main as data_cli_main


def test_data_cli_commands(tmp_path: Path, eda_csv_path: Path) -> None:
    log = ["--log-dir", str(tmp_path / "log")]
    cleaned_out = tmp_path / "cleaned.csv"
    assert data_cli_main(["audit", "--input", str(eda_csv_path), *log]) == 0
    assert data_cli_main(["clean", "--input", str(eda_csv_path), "--output", str(cleaned_out), *log]) == 0
    assert data_cli_main(["analyze", "--input", str(eda_csv_path), *log]) == 0
    assert data_cli_main(["plot", "--input", str(eda_csv_path), "--assets", str(tmp_path / "plots"), *log]) == 0
    assert (
        data_cli_main(
            [
                "report",
                "--input",
                str(eda_csv_path),
                "--report",
                str(tmp_path / "rep" / "README.md"),
                "--fragment",
                str(tmp_path / "rep" / "fragment.md"),
                "--assets",
                str(tmp_path / "rep_assets"),
                *log,
            ]
        )
        == 0
    )
    assert (
        data_cli_main(
            [
                "run",
                "--input",
                str(eda_csv_path),
                "--output",
                str(tmp_path / "all_out" / "cleaned.csv"),
                "--report",
                str(tmp_path / "all_out" / "README.md"),
                "--fragment",
                str(tmp_path / "all_out" / "fragment.md"),
                "--assets",
                str(tmp_path / "all_assets"),
                *log,
            ]
        )
        == 0
    )
    help_proc = subprocess.run(
        [sys.executable, "-m", "src.data", "help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0


def test_data_cli_features_fails_with_code_2(tmp_path: Path) -> None:
    assert data_cli_main(["features", "--log-dir", str(tmp_path / "log")]) == 2


def test_data_cli_exit_codes_and_debug(tmp_path: Path) -> None:
    log = ["--log-dir", str(tmp_path / "log")]
    assert (
        data_cli_main(["clean", "--input", str(tmp_path / "missing.csv"), "--output", str(tmp_path / "o.csv"), *log])
        == 3
    )
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    assert (
        data_cli_main(["clean", "--input", str(empty), "--output", str(tmp_path / "o2.csv"), *log])
        == 4
    )
    bad = tmp_path / "bad.xyz"
    bad.write_text("bad", encoding="utf-8")
    assert (
        data_cli_main(["clean", "--input", str(bad), "--output", str(tmp_path / "o3.csv"), *log])
        == 5
    )
    assert (
        data_cli_main(
            ["--debug", "clean", "--input", str(tmp_path / "missing.csv"), "--output", str(tmp_path / "o4.csv"), *log]
        )
        == 3
    )
