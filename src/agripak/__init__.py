from __future__ import annotations

import importlib
import sys
from collections.abc import Sequence
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

_MODULES: dict[str, str] = {
    "data": "src.data.cli",
    "preprocess": "src.preprocess.cli",
    "model": "src.model.cli",
    "report": "src.common.report",
}

_HELP_TEXT = """Usage: agripak <module> [command] [options]

Modules:
  data        EDA, 5-step cleaning, leakage audit, charts, and report
              Commands: run, audit, clean, analyze, plot, report, help
  preprocess  Feature engineering, encoding, scaling, selection, split, CV
              Commands: run, transform, encode, scale, select, split, evaluate, plot, report, help
  model       Baseline Logistic Regression and 6-model CV comparison
              Commands: run, compare, plot, report, baseline, help
  report      Assemble combined report from src/assets/fragments/*.md

Examples:
  agripak data run --input data/raw
  agripak preprocess split --input data/clean/crop_data_features.csv --target low_yield_risk
  agripak model baseline --input data/splits --target low_yield_risk
  agripak model run --input data/splits --target low_yield_risk
  agripak report"""


def _ensure_repo_root_on_path() -> None:
    repo_root = str(Path(__file__).resolve().parents[2])
    if (Path(repo_root) / "src").is_dir() and repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_repo_root_on_path()
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help", "help"}:
        Console(markup=False).print(
            Panel(_HELP_TEXT, title="agripak", border_style="cyan")
        )
        return 0
    module_key, rest = args[0], args[1:]
    target = _MODULES.get(module_key)
    if target is None:
        choices = ", ".join(sorted(_MODULES))
        Console(stderr=True).print(
            f"[bold red][InvalidArgumentError code=2] Unknown module '{module_key}'. Available: {choices}[/bold red]"
        )
        return 2
    mod = importlib.import_module(target)
    return int(mod.main(rest))
