import argparse
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.errors import EXIT_CODE_TABLE, EXIT_SUCCESS
from src.common.io import write_text_file
from src.common.validation import is_missing_scalar

_FRAGMENTS_DIR = Path("src/assets/fragments")
DATA_FRAGMENT_PATH = _FRAGMENTS_DIR / "data.md"
PREPROCESS_FRAGMENT_PATH = _FRAGMENTS_DIR / "preprocess.md"
COMBINED_REPORT_PATH = Path("src/data/README.md")

write_fragment = write_text_file


def _format_cell(value: object, float_digits: int) -> str:
    if is_missing_scalar(value):
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        return str(numeric) if math.isinf(numeric) else f"{numeric:.{float_digits}f}"
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def dataframe_to_markdown(
    df: pd.DataFrame,
    float_digits: int = 3,
    max_rows: int | None = None,
    include_index: bool = False,
) -> str:
    if len(df.columns) == 0 and not include_index:
        return "| (empty) |\n| --- |"
    view = df.head(max_rows) if max_rows is not None and max_rows >= 0 else df
    headers: list[str] = []
    if include_index:
        index_name = view.index.name if view.index.name is not None else "index"
        headers.append(_format_cell(index_name, float_digits))
    headers.extend(_format_cell(col, float_digits) for col in view.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in view.itertuples(index=include_index, name=None):
        lines.append(
            "| " + " | ".join(_format_cell(v, float_digits) for v in row) + " |"
        )
    return "\n".join(lines)


def append_markdown_table(
    lines: list[str],
    title: str,
    df: pd.DataFrame,
    max_rows: int = 12,
    empty_note: str = "_No records available._",
    float_digits: int = 3,
) -> None:
    lines.extend([f"### {title}", ""])
    lines.append(
        empty_note
        if df.empty
        else dataframe_to_markdown(df, float_digits=float_digits, max_rows=max_rows)
    )
    lines.append("")


def render_plot_markdown(
    plot_map: dict[str, Any],
    plot_id: str,
    asset_prefix: str,
    fallback_title: str,
) -> list[str]:
    artifact = plot_map.get(plot_id)
    if artifact is None:
        return [f"_{fallback_title}: not generated._", ""]
    if not getattr(artifact, "generated", False) or getattr(artifact, "path", None) is None:
        reason = getattr(artifact, "skip_reason", "") or "skipped"
        return [f"_{getattr(artifact, 'title', fallback_title)}: skipped ({reason})._", ""]
    prefix = asset_prefix.rstrip("/")
    filename = artifact.path.name
    rel = f"{prefix}/{filename}" if prefix else filename
    return [f"![{artifact.title}]({rel})", "", f"_{artifact.caption}_", ""]


def render_exit_code_table() -> str:
    lines = ["| code | name | meaning |", "| --- | --- | --- |"]
    lines.extend(
        f"| {code} | {name} | {meaning} |" for code, name, meaning in EXIT_CODE_TABLE
    )
    return "\n".join(lines)


def relative_asset_prefix(assets_dir: Path, doc_dir: Path) -> str:
    rel = os.path.relpath(Path(assets_dir).resolve(), Path(doc_dir).resolve())
    return Path(rel).as_posix()


def _read_fragment_or_notice(fragment_path: Path, title: str, cli_command: str) -> str:
    path = Path(fragment_path)
    if path.is_file():
        content = path.read_text(encoding="utf-8").strip()
        if content:
            return content
    return "\n".join(
        [
            f"## {title}",
            "",
            f"_Report fragment `{path}` has not been generated yet._",
            "",
            "Run the following command to generate it:",
            "",
            "```bash",
            cli_command,
            "```",
        ]
    )


def _reproducibility_section() -> str:
    return "\n".join(
        [
            "## 6. CLI Exit Codes & Reproducibility",
            "",
            render_exit_code_table(),
            "",
            "```bash",
            "python -m src.data run --input data/raw --output src/data --assets src/assets",
            "python -m src.preprocess report --input data/raw --output src/preprocess --assets src/assets",
            "python -m src.common.report --data-fragment src/assets/fragments/data.md --preprocess-fragment src/assets/fragments/preprocess.md --output src/data/README.md",
            "```",
            "",
            "## License",
            "",
            "This project is licensed under the MIT License.",
        ]
    )


def assemble_combined_report(
    output_path: Path = COMBINED_REPORT_PATH,
    data_fragment_path: Path = DATA_FRAGMENT_PATH,
    preprocess_fragment_path: Path = PREPROCESS_FRAGMENT_PATH,
) -> Path:
    data_section = _read_fragment_or_notice(
        data_fragment_path,
        "Data Analysis Report",
        "python -m src.data run --input data/raw --output src/data --assets src/assets",
    )
    preprocess_section = _read_fragment_or_notice(
        preprocess_fragment_path,
        "Preprocessing Report",
        "python -m src.preprocess report --input data/raw --output src/preprocess --assets src/assets",
    )
    combined = (
        "\n\n".join([data_section, preprocess_section, _reproducibility_section()])
        + "\n"
    )
    return write_text_file(combined, output_path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.common.report")
    parser.add_argument("--data-fragment", type=Path, default=DATA_FRAGMENT_PATH)
    parser.add_argument(
        "--preprocess-fragment", type=Path, default=PREPROCESS_FRAGMENT_PATH
    )
    parser.add_argument("--output", type=Path, default=COMBINED_REPORT_PATH)
    args = parser.parse_args(list(argv) if argv is not None else None)
    assemble_combined_report(
        output_path=args.output,
        data_fragment_path=args.data_fragment,
        preprocess_fragment_path=args.preprocess_fragment,
    )
    return EXIT_SUCCESS


if __name__ == "__main__":
    raise SystemExit(main())
