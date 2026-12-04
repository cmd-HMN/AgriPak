from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rich.console import Console

from src.common.cli import CLISpec, print_summary_table, run_cli_app, run_with_progress
from src.common.errors import EXIT_SUCCESS, InvalidArgumentError

_SPEC = CLISpec(
    prog="python -m src.data",
    description="AgriPak Exploratory Data Analysis & Reporting Pipeline",
    default_input="data/raw",
    default_output="src/data/cleaned_data.csv",
    default_log_dir="log",
)

_SUBCOMMANDS = ("run", "audit", "clean", "analyze", "plot", "report", "help")

_EXTRA_ARGS: tuple[tuple[str, type[Any], Any], ...] = (
    ("--assets", Path, Path("src/assets")),
    ("--report", Path, Path("src/data/README.md")),
    ("--fragment", Path, Path("src/assets/fragments/data.md")),
    ("--preprocess-fragment", Path, Path("src/assets/fragments/preprocess.md")),
    ("--min-n", int, None),
    ("--n-splits", int, 5),
    ("--leak-threshold", float, 0.90),
)

_STAGE_CFG: dict[str, tuple[str, bool, bool, bool]] = {
    "analyze": ("Data Analysis", False, False, False),
    "plot": ("Data Plots", False, True, False),
    "report": ("Data Report", False, False, True),
    "run": ("Data Pipeline", True, False, True),
}


def _configure_extra(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("command", nargs="?", default="run", choices=_SUBCOMMANDS)
    for flag, arg_type, default in _EXTRA_ARGS:
        parser.add_argument(flag, type=arg_type, default=default)


def _resolve_csv_output(output: Path) -> Path:
    return output if output.suffix else output / "cleaned_data.csv"


def _cmd_audit(args: argparse.Namespace, console: Console, logger: logging.Logger) -> int:
    def _run(tick: Any) -> tuple[int, int, Any]:
        from src.common.io import load_dataset
        from src.data.analysis import audit_data_quality

        tick("Loading dataset", 20.0)
        raw_df = load_dataset(args.input)
        tick("Auditing quality", 35.0)
        return len(raw_df), len(raw_df.columns), audit_data_quality(raw_df)

    rows, cols, qa = run_with_progress(console, 100.0, "Auditing Data", _run)
    logger.info("Audit complete: %d rows, %d cols", rows, cols)
    print_summary_table(
        console,
        "Data Audit",
        [("Rows", f"{rows:,}"), ("Columns", str(cols)), ("Duplicates", str(qa.duplicate_count))],
    )
    return EXIT_SUCCESS


def _cmd_clean(args: argparse.Namespace, console: Console, logger: logging.Logger) -> int:
    out_path = _resolve_csv_output(args.output)

    def _run(tick: Any) -> Any:
        from src.common.io import load_dataset, save_dataframe
        from src.data.cleaning import clean_dataset

        tick("Loading dataset", 15.0)
        raw_df = load_dataset(args.input)
        tick("Cleaning dataset", 20.0)
        res = clean_dataset(raw_df, on_step=lambda s: tick(s, 9.0))
        tick("Saving cleaned CSV", 5.0)
        save_dataframe(res.data, out_path, source_input=args.input)
        return res

    res = run_with_progress(console, 100.0, "Cleaning Data", _run)
    logger.info("Cleaned data written to %s (%d rows)", out_path, res.rows_after)
    print_summary_table(
        console,
        "Data Cleaning",
        [("Rows Before", f"{res.rows_before:,}"), ("Rows After", f"{res.rows_after:,}"), ("Output", str(out_path))],
    )
    return EXIT_SUCCESS


def _run_stages(
    args: argparse.Namespace,
    console: Console,
    logger: logging.Logger,
    title: str,
    *,
    save_csv: bool = False,
    make_plots: bool = False,
    make_report: bool = False,
) -> int:
    def _run(tick: Any) -> tuple[Any, list[Any], Path | None]:
        from src.common.io import load_dataset, save_dataframe
        from src.data.analysis import run_full_analysis
        from src.data.cleaning import clean_dataset
        from src.data.plots_interactions import generate_all_plots
        from src.data.report import generate_report

        tick("Loading dataset", 5.0)
        raw_df = load_dataset(args.input)
        tick("Cleaning dataset", 10.0)
        clean_res = clean_dataset(raw_df, on_step=lambda s: tick(s, 3.0))
        if save_csv:
            tick("Saving cleaned CSV", 5.0)
            save_dataframe(clean_res.data, _resolve_csv_output(args.output), source_input=args.input)
        tick("Running analysis", 10.0)
        bundle = run_full_analysis(
            clean_res.data,
            clean_res.schema,
            raw_text_df=raw_df,
            min_n=args.min_n,
            n_splits=args.n_splits,
            leak_threshold=args.leak_threshold,
        )
        plots: list[Any] = []
        out_report: Path | None = None
        if make_plots or make_report:
            tick("Generating plots", 20.0)
            plots = generate_all_plots(
                clean_res.data, bundle, args.assets, on_plot=lambda name: tick(f"Plot {name}", 3.0)
            )
        if make_report:
            tick("Writing report", 8.0)
            out_report = generate_report(
                raw_df,
                clean_res,
                bundle,
                plots,
                args.input,
                report_path=args.report,
                fragment_path=args.fragment,
                preprocess_fragment_path=args.preprocess_fragment,
            )
        return bundle, plots, out_report

    bundle, plots, out = run_with_progress(console, 100.0, title, _run)
    generated = sum(1 for p in plots if p.generated)
    rows: list[tuple[str, str]] = [("Rows", f"{bundle.row_count:,}")]
    if not (make_plots or make_report):
        rows.extend([("Columns", str(bundle.col_count)), ("Leakage Flags", str(len(bundle.flagged_leakage_columns)))])
    else:
        rows.append(("Plots", f"{generated}/{len(plots)}"))
    if make_plots and not make_report:
        rows.append(("Assets Dir", str(args.assets)))
    if save_csv:
        rows.append(("Cleaned CSV", str(_resolve_csv_output(args.output))))
    if out is not None:
        rows.append(("Report", str(out)))
    logger.info("%s complete: %d rows", title, bundle.row_count)
    print_summary_table(console, title, rows)
    return EXIT_SUCCESS


def _execute(args: argparse.Namespace, console: Console, logger: logging.Logger) -> int:
    if args.command == "audit":
        return _cmd_audit(args, console, logger)
    if args.command == "clean":
        return _cmd_clean(args, console, logger)
    if args.command in _STAGE_CFG:
        title, save_csv, make_plots, make_report = _STAGE_CFG[args.command]
        return _run_stages(
            args, console, logger, title, save_csv=save_csv, make_plots=make_plots, make_report=make_report
        )
    raise InvalidArgumentError(f"Unknown command: {args.command}")


def main(argv: Sequence[str] | None = None) -> int:
    return run_cli_app(_SPEC, argv, _execute, configure_extra=_configure_extra, logger_name="agripak.data")
