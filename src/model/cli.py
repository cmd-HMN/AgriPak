from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rich.console import Console

from src.common.cli import (
    CLISpec,
    build_cli_parser,
    print_cli_help,
    print_summary_table,
    run_cli_app,
    run_with_progress,
)
from src.common.core.errors import EXIT_SUCCESS, InvalidArgumentError

_SPEC = CLISpec(
    prog="python -m src.model",
    description="AgriPak Model Comparison, Reporting & Baseline CLI",
    default_input="data/splits",
    default_output=None,
    default_log_dir="log",
)

_SUBCOMMANDS = ("run", "compare", "plot", "report", "baseline", "help")
_DEFAULT_MODEL_OUT = Path("src/model")
_DEFAULT_ASSETS_DIR = Path("src/model/assets")


def _configure_extra(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "command",
        nargs="?",
        default="baseline",
        choices=_SUBCOMMANDS,
    )
    parser.add_argument("--target", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument(
        "--output", "--output-dir", dest="output", type=Path, default=None
    )
    parser.add_argument("--assets", type=Path, default=_DEFAULT_ASSETS_DIR)


def _cmd_baseline(
    args: argparse.Namespace, console: Console, logger: logging.Logger
) -> int:
    state: dict[str, Any] = {}

    def _run(tick: Any) -> None:
        tick("Loading modules", 0.0)
        from src.model.baseline.logistic import (
            load_split_folder,
            train_evaluate_logistic,
        )

        tick("Loading train/test splits", 20.0)
        train_df, test_df = load_split_folder(Path(args.input))
        tick("Training Logistic Regression baseline", 55.0)
        metrics = train_evaluate_logistic(
            train_df,
            test_df,
            target_column=args.target,
            random_state=args.seed,
        )
        state["metrics"] = metrics
        if args.output is not None:
            tick("Saving metrics JSON", 15.0)
            from src.common.core.io import write_text_file

            out_path = (
                Path(args.output)
                if Path(args.output).suffix
                else Path(args.output) / "baseline_metrics.json"
            )
            state["out_path"] = write_text_file(
                json.dumps(asdict(metrics), indent=2) + "\n", out_path
            )

    run_with_progress(console, 100.0, "Logistic Regression Baseline", _run)
    m = state["metrics"]
    logger.info(
        "Baseline test metrics: acc=%.4f prec=%.4f rec=%.4f f1=%.4f auc=%.4f",
        m.accuracy,
        m.precision,
        m.recall,
        m.f1,
        m.roc_auc,
    )
    rows = [
        ("Target", m.target_column),
        ("Train / Test Rows", f"{m.train_rows:,} / {m.test_rows:,}"),
        ("Features Used", str(m.n_features)),
        ("Accuracy", f"{m.accuracy:.4f}"),
        ("Precision", f"{m.precision:.4f}"),
        ("Recall", f"{m.recall:.4f}"),
        ("F1 Score", f"{m.f1:.4f}"),
        ("ROC-AUC", f"{m.roc_auc:.4f}"),
    ]
    if "out_path" in state:
        rows.append(("Metrics JSON", str(state["out_path"])))
    print_summary_table(console, "Logistic Regression Baseline (Test Set)", rows)
    return EXIT_SUCCESS


def _cmd_comparison_workflow(
    args: argparse.Namespace,
    console: Console,
    logger: logging.Logger,
    with_plots: bool,
    with_report: bool,
) -> int:
    state: dict[str, Any] = {}
    assets_dir = Path(args.assets)
    output_dir = Path(args.output) if args.output is not None else _DEFAULT_MODEL_OUT

    def _run(tick: Any) -> None:
        tick("Loading comparison modules", 0.0)
        from src.model.comparison.evaluate import (
            run_comparison_from_dir,
            save_comparison_results,
        )

        bundle = run_comparison_from_dir(
            Path(args.input),
            target_column=args.target,
            n_splits=int(args.cv_splits),
            random_state=int(args.seed),
            on_model=lambda name: tick(f"Evaluating {name}", 11.0),
        )
        state["bundle"] = bundle
        tick("Saving CSV & Markdown comparison tables", 6.0)
        csv_path, md_path = save_comparison_results(bundle, assets_dir)
        state["csv_path"] = csv_path
        state["md_path"] = md_path
        plots: list[Any] = []
        if with_plots or with_report:
            from src.model.outputs.charts import generate_model_plots

            plots = generate_model_plots(
                bundle,
                assets_dir,
                on_plot=lambda pid: tick(f"Plotting {pid}", 6.0),
            )
            state["plots"] = plots
        if with_report:
            tick("Assembling src/model/README.md", 10.0)
            from src.model.outputs.reporting import generate_model_reports

            readme_path, fragment_path = generate_model_reports(
                bundle, plots, output_dir=output_dir, assets_dir=assets_dir
            )
            state["readme_path"] = readme_path
            state["fragment_path"] = fragment_path

    run_with_progress(console, 100.0, f"Model Pipeline ({args.command})", _run)
    bundle = state["bundle"]
    top = bundle.comparison_df.iloc[0]
    logger.info(
        "Selected model=%s cv_f1=%.4f test_f1=%.4f test_rec=%.4f test_auc=%.4f",
        bundle.selected_model,
        float(top["cv_f1_mean"]),
        float(top["test_f1"]),
        float(top["test_recall"]),
        float(top["test_roc_auc"]),
    )
    rows = [
        ("Target", bundle.target_column),
        ("Train / Test Rows", f"{bundle.train_rows:,} / {bundle.test_rows:,}"),
        ("Models Compared", str(len(bundle.comparison_df))),
        ("Selected Model", bundle.selected_model),
        (
            "Selected CV F1",
            f"{float(top['cv_f1_mean']):.4f} ± {float(top['cv_f1_std']):.4f}",
        ),
        ("Selected Test F1", f"{float(top['test_f1']):.4f}"),
        ("Selected Test Recall", f"{float(top['test_recall']):.4f}"),
        ("Selected Test ROC-AUC", f"{float(top['test_roc_auc']):.4f}"),
        ("Comparison CSV", str(state["csv_path"])),
        ("Comparison MD", str(state["md_path"])),
    ]
    if "plots" in state:
        generated = sum(1 for art in state["plots"] if art.generated)
        rows.append(("Charts Generated", f"{generated}/{len(state['plots'])}"))
    if "readme_path" in state:
        rows.append(("Model README", str(state["readme_path"])))
    print_summary_table(console, "AgriPak Model Comparison Summary", rows)
    return EXIT_SUCCESS


def _execute(args: argparse.Namespace, console: Console, logger: logging.Logger) -> int:
    if args.command == "help":
        print_cli_help(build_cli_parser(_SPEC, _configure_extra), console)
        return EXIT_SUCCESS
    if args.command == "baseline":
        return _cmd_baseline(args, console, logger)
    if args.command == "compare":
        return _cmd_comparison_workflow(
            args, console, logger, with_plots=False, with_report=False
        )
    if args.command == "plot":
        return _cmd_comparison_workflow(
            args, console, logger, with_plots=True, with_report=False
        )
    if args.command in {"report", "run"}:
        return _cmd_comparison_workflow(
            args, console, logger, with_plots=True, with_report=True
        )
    raise InvalidArgumentError(f"Unknown command: {args.command}")


def main(argv: Sequence[str] | None = None) -> int:
    return run_cli_app(
        _SPEC,
        argv,
        _execute,
        configure_extra=_configure_extra,
        logger_name="agripak.model",
    )
