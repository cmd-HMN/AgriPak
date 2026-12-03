import argparse
import logging
from collections.abc import Callable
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

_DEFAULT_OUT = Path("src/preprocess")
_DEFAULT_ASSETS = Path("src/assets")
_DEFAULT_COMBINED_REPORT = Path("src/data/README.md")
_CLI_SPEC = CLISpec(
    prog="python -m src.preprocess",
    description="AgriPak preprocessing, feature engineering, selection, and CV evaluation CLI.",
    default_input="data/raw",
    default_output=str(_DEFAULT_OUT),
)


def _configure_extra(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=["run", "transform", "encode", "scale", "select", "split", "evaluate", "plot", "report", "help"],
    )
    parser.add_argument("--assets", type=Path, default=_DEFAULT_ASSETS)
    parser.add_argument("--scale-method", default="standard")
    parser.add_argument("--encode-method", default="onehot")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target", type=str, default=None)
    parser.add_argument("--combined-report", type=Path, default=None)


def _resolve_combined_report(args: argparse.Namespace) -> Path | None:
    if args.combined_report is not None:
        return Path(args.combined_report)
    out_dir = Path(args.output)
    return _DEFAULT_COMBINED_REPORT if out_dir in {_DEFAULT_OUT, Path("data/clean")} else None


def _run_simple_cmd(
    console: Console,
    total: float,
    label: str,
    runner: Callable[[Any], Any],
    summary_title: str,
    rows_fn: Callable[[Any], list[tuple[str, str]]],
) -> int:
    state: dict[str, Any] = {}

    def _run(tick: Any) -> None:
        state["res"] = runner(tick)

    run_with_progress(console, total, label, _run)
    print_summary_table(console, summary_title, rows_fn(state["res"]))
    return EXIT_SUCCESS


def _run_and_report(
    args: argparse.Namespace,
    console: Console,
    *,
    label: str,
    summary_title: str,
    summary_rows_fn: Callable[[dict[str, Any]], list[tuple[str, str]]],
) -> int:
    out_dir, assets_dir = Path(args.output), Path(args.assets)

    def _runner(tick: Any) -> dict[str, Any]:
        tick("Loading modules", 0.0)
        from src.common.io import load_dataset
        from src.common.report import relative_asset_prefix
        from src.preprocess.charts import generate_preprocess_plots
        from src.preprocess.pipeline import run_preprocess_pipeline
        from src.preprocess.report import generate_preprocess_reports

        tick("Loading dataset", 10.0)
        df = load_dataset(Path(args.input))
        tick("Running preprocessing pipeline", 10.0)
        bundle = run_preprocess_pipeline(
            df, scale_method=args.scale_method, encode_method=args.encode_method
        )
        tick("Generating plots", 45.0)
        plots = generate_preprocess_plots(
            bundle, assets_dir, on_plot=lambda p: tick(f"Plot {p}", 6.25)
        )
        tick("Writing reports", 5.0)
        prefix = relative_asset_prefix(assets_dir, out_dir)
        paths = generate_preprocess_reports(
            bundle, plots, out_dir, prefix, _resolve_combined_report(args)
        )
        return {"rows": len(df), "bundle": bundle, "paths": paths}

    return _run_simple_cmd(console, 100.0, label, _runner, summary_title, summary_rows_fn)


def _cmd_run(args: argparse.Namespace, console: Console) -> int:
    return _run_and_report(
        args,
        console,
        label="Preprocess Pipeline",
        summary_title="Preprocess Pipeline",
        summary_rows_fn=lambda s: [
            ("Rows", str(s["rows"])),
            ("Selected", str(len(s["bundle"].selection.selected_features))),
            ("Ablation Delta", f"{s['bundle'].evaluation.ablation_delta:+.4f}"),
        ],
    )


def _cmd_report(args: argparse.Namespace, console: Console) -> int:
    return _run_and_report(
        args,
        console,
        label="Preprocess Report",
        summary_title="Reports",
        summary_rows_fn=lambda s: [
            ("README", str(s["paths"][0])),
            ("Fragment", str(s["paths"][1])),
        ],
    )


def _cmd_transform(args: argparse.Namespace, console: Console) -> int:
    in_path = Path(args.input)
    out_file = Path(args.output) / "engineered.csv"

    def _runner(tick: Any) -> Any:
        tick("Loading modules")
        from src.common.io import load_dataset, save_dataframe
        from src.preprocess.features import engineer_features

        tick("Engineering features")
        res = engineer_features(load_dataset(in_path))
        tick("Saving CSV")
        save_dataframe(res.df, out_file, source_input=in_path)
        return res

    return _run_simple_cmd(
        console,
        3,
        "Transform Features",
        _runner,
        "Transform",
        lambda r: [("Engineered", ", ".join(r.engineered_cols)), ("Output", str(out_file))],
    )


def _cmd_encode(args: argparse.Namespace, console: Console) -> int:
    def _runner(tick: Any) -> Any:
        tick("Loading modules")
        from src.common.io import load_dataset
        from src.common.schema import infer_schema
        from src.preprocess.pipeline import encode_categorical_columns

        tick("Encoding categoricals")
        df = load_dataset(Path(args.input))
        return encode_categorical_columns(
            df, list(infer_schema(df, resolve_driver_ranks=False).categorical), method=args.encode_method
        )

    return _run_simple_cmd(
        console,
        2,
        "Encode Categoricals",
        _runner,
        "Encode",
        lambda r: [
            ("Method", r.method),
            ("Source", str(len(r.source_columns))),
            ("Encoded", str(len(r.encoded_columns))),
        ],
    )


def _cmd_scale(args: argparse.Namespace, console: Console) -> int:
    def _runner(tick: Any) -> Any:
        tick("Loading modules")
        from src.common.io import load_dataset
        from src.common.schema import infer_schema
        from src.preprocess.pipeline import scale_numeric_columns

        tick("Scaling numerics")
        df = load_dataset(Path(args.input))
        return scale_numeric_columns(
            df, list(infer_schema(df, resolve_driver_ranks=False).numeric_columns), method=args.scale_method
        )

    return _run_simple_cmd(
        console,
        2,
        "Scale Numerics",
        _runner,
        "Scale",
        lambda r: [
            ("Method", r.method),
            ("Scaled", str(len(r.scaled_columns))),
            ("Zero-Var", str(len(r.zero_variance_columns))),
        ],
    )


def _cmd_select(args: argparse.Namespace, console: Console) -> int:
    def _runner(tick: Any) -> Any:
        tick("Loading modules")
        from src.common.io import load_dataset
        from src.common.schema import infer_schema
        from src.preprocess.features import engineer_features, select_features

        tick("Selecting features")
        df = load_dataset(Path(args.input))
        schema = infer_schema(df)
        eng = engineer_features(df, schema)
        return select_features(eng.df, schema, eng.engineered_cols)

    return _run_simple_cmd(
        console,
        2,
        "Select Features",
        _runner,
        "Selection",
        lambda s: [("Selected", str(len(s.selected_features))), ("Dropped", str(len(s.dropped_features)))],
    )


def _cmd_evaluate(args: argparse.Namespace, console: Console) -> int:
    def _runner(tick: Any) -> Any:
        tick("Loading modules")
        from src.common.io import load_dataset
        from src.common.schema import infer_schema
        from src.preprocess.features import engineer_features, select_features
        from src.preprocess.pipeline import evaluate_feature_sets

        tick("Running CV evaluation")
        df = load_dataset(Path(args.input))
        schema = infer_schema(df)
        eng = engineer_features(df, schema)
        sel = select_features(eng.df, schema, eng.engineered_cols)
        return evaluate_feature_sets(eng.df, schema, sel)

    return _run_simple_cmd(
        console,
        2,
        "CV Evaluation",
        _runner,
        "CV Evaluation",
        lambda ev: [("Ablation Delta", f"{ev.ablation_delta:+.4f}"), ("Noise Lift", f"{ev.noise_lift:+.4f}")],
    )


def _cmd_plot(args: argparse.Namespace, console: Console) -> int:
    def _runner(tick: Any) -> Any:
        tick("Loading modules")
        from src.common.io import load_dataset
        from src.preprocess.charts import generate_preprocess_plots
        from src.preprocess.pipeline import run_preprocess_pipeline

        tick("Loading dataset")
        bundle = run_preprocess_pipeline(load_dataset(Path(args.input)), run_cv=True)
        tick("Generating plots")
        return generate_preprocess_plots(bundle, Path(args.assets))

    return _run_simple_cmd(
        console,
        4,
        "Preprocess Plots",
        _runner,
        "Plots",
        lambda plots: [
            ("Generated", str(created := sum(1 for p in plots if p.path is not None))),
            ("Skipped", str(len(plots) - created)),
        ],
    )


def _cmd_split(args: argparse.Namespace, console: Console) -> int:
    in_path = Path(args.input)
    out_dir = Path("data/splits") if Path(args.output) == _DEFAULT_OUT else Path(args.output)

    def _runner(tick: Any) -> Any:
        tick("Loading modules", 0.0)
        from src.common.io import load_dataset
        from src.preprocess.splitting import save_train_test_split, split_train_test

        tick("Loading dataset", 20.0)
        df = load_dataset(in_path)
        tick("Creating stratified split", 40.0)
        res = split_train_test(
            df, target_column=args.target, test_size=args.test_size, random_state=args.seed
        )
        tick("Saving train/test CSVs", 30.0)
        return save_train_test_split(res, out_dir, source_input=in_path)

    return _run_simple_cmd(
        console,
        100.0,
        "Stratified Split",
        _runner,
        "Stratified Train-Test Split",
        lambda res: [
            ("Target", res.target_column),
            ("Seed / Test Size", f"{res.random_state} / {res.test_size:.0%}"),
            ("Train Rows", f"{len(res.train_df):,} ({res.train_positive_rate:.1%} pos)"),
            ("Test Rows", f"{len(res.test_df):,} ({res.test_positive_rate:.1%} pos)"),
            ("Train CSV", str(res.train_path)),
            ("Test CSV", str(res.test_path)),
        ],
    )


def _execute(
    args: argparse.Namespace, console: Console, _logger: logging.Logger
) -> int:
    handlers = {
        "run": _cmd_run,
        "transform": _cmd_transform,
        "encode": _cmd_encode,
        "scale": _cmd_scale,
        "select": _cmd_select,
        "split": _cmd_split,
        "evaluate": _cmd_evaluate,
        "plot": _cmd_plot,
        "report": _cmd_report,
    }
    if args.command == "help":
        print_cli_help(build_cli_parser(_CLI_SPEC, _configure_extra), console)
        return EXIT_SUCCESS
    if args.command not in handlers:
        raise InvalidArgumentError(f"Unknown command: {args.command}")
    return handlers[args.command](args, console)


def main(argv: list[str] | None = None) -> int:
    return run_cli_app(_CLI_SPEC, argv, _execute, configure_extra=_configure_extra)
