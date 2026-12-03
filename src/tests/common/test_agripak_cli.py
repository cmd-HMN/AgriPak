import subprocess
import sys

from agripak import main as agripak_main


def test_agripak_help_and_submodules() -> None:
    assert agripak_main([]) == 0
    assert agripak_main(["--help"]) == 0
    assert agripak_main(["data", "help"]) == 0
    assert agripak_main(["preprocess", "help"]) == 0
    assert agripak_main(["model", "help"]) == 0


def test_agripak_unknown_module_exits_2() -> None:
    assert agripak_main(["unknown_mod"]) == 2


def test_agripak_console_script_entrypoint() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import agripak, sys; sys.exit(agripak.main(['--help']))",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "agripak <module>" in proc.stdout
