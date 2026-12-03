from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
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
from src.common.errors import EXIT_SUCCESS, InvalidArgumentError

_SPEC = CLISpec(
    prog="python -m src.data",
    description="AgriPak Exploratory Data Analysis & Reporting Pipeline",
    default_input="data/raw",
    default_output="src/data/cleaned_data.csv",
    default_log_dir="log",
)

_SUBCOMMANDS = ("run", "audit", "clean", "analyze", "plot", "report", "help")


def _configure_extra(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("command", nargs="?", default="run", choices=_SUBCOMMANDS)
    parser.add_argument("--assets", type=Path, default=Path("src/data/assets"))
    parser.add_argument("--report", type=Path, default=Path("src/data/README.md"))
    parser.add_argument(
        "--fragment", type=Path, default=Path("src/assets/fragments/data.md")
    )
    parser.add_argument(
        "--preprocess-fragment",
        type=Path,
        default=Path("src/assets/fragments/preprocess.md"),
    )
    parser.add_argument("--min-n", type=int, default=None)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--leak-threshold", type=float, default=0.90)


def _resolve_csv_output(output: Path) -> Path:
    return output if output.suffix else output / "cleaned_data.csv"


def _cmd_audit(
    args: argparse.Namespace, console: Console, logger: logging.Logger
) -> int:
    state: dict[str, Any] = {}

    def _run(tick: Any) -> None:
        from src.common.io import load_dataset
        from src.data.analysis import audit_data_quality

        tick("Loading dataset", 20.0)
        raw_df = load_dataset(args.input)
        tick("Auditing quality", 35.0)
        state["rows"], state["cols"] = len(raw_df), len(raw_df.columns)
        state["qa"] = audit_data_quality(raw_df)

    run_with_progress(console, 100.0, "Auditing Data", _run)
    qa = state["qa"]
    logger.info("Audit complete: %d rows, %d cols", state["rows"], state["cols"])
    print_summary_table(
        console,
        "Data Audit",
        [
            ("Rows", f"{state['rows']:,}"),
            ("Columns", str(state["cols"])),
            ("Duplicates", str(qa.duplicate_count)),
        ],
    )
    return EXIT_SUCCESS


def _cmd_clean(
    args: argparse.Namespace, console: Console, logger: logging.Logger
) -> int:
    out_path = _resolve_csv_output(args.output)
    state: dict[str, Any] = {}

    def _run(tick: Any) -> None:
        from src.common.io import load_dataset, save_dataframe
        from src.data.cleaning import clean_dataset

        tick("Loading dataset", 15.0)
        raw_df = load_dataset(args.input)
        tick("Cleaning dataset", 20.0)
        res = clean_dataset(raw_df, on_step=lambda s: tick(s, 9.0))
        tick("Saving cleaned CSV", 5.0)
        save_dataframe(res.data, out_path, source_input=args.input)
        state["res"] = res

    run_with_progress(console, 100.0, "Cleaning Data", _run)
    res = state["res"]
    logger.info("Cleaned data written to %s (%d rows)", out_path, res.rows_after)
    print_summary_table(
        console,
        "Data Cleaning",
        [
            ("Rows Before", f"{res.rows_before:,}"),
            ("Rows After", f"{res.rows_after:,}"),
            ("Output", str(out_path)),
        ],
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
    state: dict[str, Any] = {}

    def _run(tick: Any) -> None:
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
            save_dataframe(
                clean_res.data,
                _resolve_csv_output(args.output),
                source_input=args.input,
            )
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
                clean_res.data,
                bundle,
                args.assets,
                on_plot=lambda name: tick(f"Plot {name}", 3.0),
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
        state.update(bundle=bundle, plots=plots, out_report=out_report)

    run_with_progress(console, 100.0, title, _run)
    bundle, plots, out = state["bundle"], state["plots"], state["out_report"]
    generated = sum(1 for p in plots if p.generated)
    rows: list[tuple[str, str]] = [("Rows", f"{bundle.row_count:,}")]
    if not (make_plots or make_report):
        rows.extend(
            [
                ("Columns", str(bundle.col_count)),
                ("Leakage Flags", str(len(bundle.flagged_leakage_columns))),
            ]
        )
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
    if args.command == "help":
        print_cli_help(build_cli_parser(_SPEC, _configure_extra), console)
        return EXIT_SUCCESS
    if args.command == "audit":
        return _cmd_audit(args, console, logger)
    if args.command == "clean":
        return _cmd_clean(args, console, logger)
    stage_cfg = {
        "analyze": ("Data Analysis", False, False, False),
        "plot": ("Data Plots", False, True, False),
        "report": ("Data Report", False, False, True),
        "run": ("Data Pipeline", True, False, True),
    }
    if args.command in stage_cfg:
        title, save_csv, make_plots, make_report = stage_cfg[args.command]
        return _run_stages(
            args,
            console,
            logger,
            title,
            save_csv=save_csv,
            make_plots=make_plots,
            make_report=make_report,
        )
    raise InvalidArgumentError(f"Unknown command: {args.command}")


def main(argv: Sequence[str] | None = None) -> int:
    return run_cli_app(
        _SPEC,
        argv,
        _execute,
        configure_extra=_configure_extra,
        logger_name="agripak.data",
    )
