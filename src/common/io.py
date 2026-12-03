from pathlib import Path

import pandas as pd

from src.common.errors import (
    EmptyDataError,
    InputNotFoundError,
    InvalidArgumentError,
    MalformedDataError,
    ReportWriteError,
)
from src.common.validation import ensure_not_overwriting_input


def ensure_directory(path: Path) -> Path:
    target = Path(path)
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ReportWriteError(f"Unable to create directory '{target}': {exc}") from exc
    return target


def _resolve_csv_files(input_path: Path) -> list[Path]:
    path = Path(input_path)
    if not path.exists():
        raise InputNotFoundError(f"Input path does not exist: '{path}'")
    if path.is_file():
        if path.suffix.lower() != ".csv":
            raise MalformedDataError(
                f"Unsupported file extension '{path.suffix.lower()}' for '{path}'. Supported: ['.csv']"
            )
        return [path]
    if path.is_dir():
        files = sorted(
            p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".csv"
        )
        if not files:
            raise InputNotFoundError(f"No CSV files found in directory: '{path}'")
        return files
    raise InputNotFoundError(f"Input path is neither a file nor a directory: '{path}'")


def _read_csv_file(file_path: Path, encoding: str) -> pd.DataFrame:
    try:
        size = file_path.stat().st_size
    except OSError as exc:
        raise InputNotFoundError(
            f"Cannot access input file '{file_path}': {exc}"
        ) from exc
    if size == 0:
        raise EmptyDataError(f"Input file is empty (0 bytes): '{file_path}'")
    try:
        df = pd.read_csv(file_path, encoding=encoding)
    except pd.errors.EmptyDataError as exc:
        raise EmptyDataError(f"Input file contains no data: '{file_path}'") from exc
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError, OSError) as exc:
        raise MalformedDataError(f"Failed to parse '{file_path}': {exc}") from exc
    if df.empty or len(df.columns) == 0:
        raise EmptyDataError(f"Loaded dataset has 0 rows or 0 columns: '{file_path}'")
    return df


def load_dataset(input_path: Path, encoding: str = "utf-8") -> pd.DataFrame:
    files = _resolve_csv_files(Path(input_path))
    frames = [_read_csv_file(fp, encoding=encoding) for fp in files]
    combined = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
    if combined.empty or len(combined.columns) == 0:
        raise EmptyDataError(f"Combined dataset from '{input_path}' is empty")
    return combined


def save_dataframe(
    df: pd.DataFrame,
    output_path: Path,
    source_input: Path | None = None,
) -> Path:
    target = Path(output_path)
    ensure_not_overwriting_input(target, source_input)
    if target.suffix.lower() != ".csv":
        raise InvalidArgumentError(
            f"Unsupported output extension '{target.suffix.lower()}' for '{target}'. Supported: ['.csv']"
        )
    ensure_directory(target.parent)
    try:
        df.to_csv(target, index=False)
    except OSError as exc:
        raise ReportWriteError(
            f"Failed to write DataFrame to '{target}': {exc}"
        ) from exc
    return target


def write_text_file(content: str, output_path: Path) -> Path:
    target = Path(output_path)
    ensure_directory(target.parent)
    try:
        target.write_text(content, encoding="utf-8")
    except OSError as exc:
        raise ReportWriteError(f"Failed to write file '{target}': {exc}") from exc
    return target
