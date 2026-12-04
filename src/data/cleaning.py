from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.common.errors import EmptyDataError
from src.common.schema import DatasetSchema, infer_schema, resolve_drivers
from src.common.validation import (
    DEFAULT_BINARY_MAP,
    DEFAULT_MISSING_TOKENS,
    UNIDENTIFIED,
    as_series,
    is_identified,
    is_missing_scalar,
    to_float,
    to_numeric_series,
)


def to_int(value: Any, default: int = 0) -> int:
    if is_missing_scalar(value):
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def normalize_label(value: object, missing_tokens: frozenset[str] = DEFAULT_MISSING_TOKENS) -> str:
    if is_missing_scalar(value):
        return UNIDENTIFIED
    cleaned = " ".join(str(value).strip().split())
    return UNIDENTIFIED if not cleaned or cleaned.lower() in missing_tokens else cleaned


@dataclass
class CleaningEntry:
    step: str
    issue: str
    action: str
    rows_affected: int


@dataclass
class CleaningAudit:
    entries: list[CleaningEntry] = field(default_factory=list)

    def add(self, step: str, issue: str, action: str, rows_affected: int) -> None:
        self.entries.append(CleaningEntry(step, issue, action, int(rows_affected)))

    def to_dataframe(self) -> pd.DataFrame:
        if not self.entries:
            return pd.DataFrame(columns=["step", "issue", "action", "rows_affected"])
        return pd.DataFrame([asdict(e) for e in self.entries])


@dataclass
class CleaningResult:
    data: pd.DataFrame
    audit: CleaningAudit
    schema: DatasetSchema
    rows_before: int
    rows_after: int
    memory_mb_before: float
    memory_mb_after: float


def _memory_usage_mb(df: pd.DataFrame) -> float:
    return round(to_float(df.memory_usage(deep=True).sum()) / (1024.0 * 1024.0), 4)


def _compact_int_dtype(series: pd.Series) -> str:
    if bool(series.isna().any()):
        return "Int64"
    lo, hi = to_int(series.min()), to_int(series.max())
    for name, np_type in (("int8", np.int8), ("int16", np.int16), ("int32", np.int32)):
        info = np.iinfo(np_type)
        if lo >= info.min and hi <= info.max:
            return name
    return "int64"


def _normalize_text_columns(
    result: pd.DataFrame,
    schema: DatasetSchema,
    audit: CleaningAudit,
    missing_tokens: frozenset[str],
) -> pd.DataFrame:
    cols = list(schema.categorical + schema.text_columns + schema.unidentified_columns) + [
        c for c in schema.binary_flags if c in result.columns and not pd.api.types.is_numeric_dtype(as_series(result, c).dtype)
    ]
    for col in cols:
        if col not in result.columns:
            continue
        orig = as_series(result, col)
        orig_na = orig.isna()
        text = orig.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        is_miss = orig_na | text.isna() | (text == "") | text.str.lower().isin(missing_tokens)
        norm = text.astype("object").mask(is_miss, np.nan)
        affected = to_int((~((orig_na & norm.isna()) | (orig.astype(str) == norm.astype(str)))).sum())
        result[col] = norm
        if affected > 0:
            audit.add("normalize_text", f"Whitespace or placeholder tokens in '{col}'", "Stripped whitespace and standardized missing tokens", affected)
    return result


def _coerce_column_types(
    result: pd.DataFrame,
    schema: DatasetSchema,
    audit: CleaningAudit,
    binary_map: Mapping[str, int],
    missing_tokens: frozenset[str],
) -> pd.DataFrame:
    specs: tuple[tuple[tuple[str, ...], Callable[[pd.Series], pd.Series], str, str], ...] = (
        (schema.numeric_columns, to_numeric_series, "Non-numeric values in '{}'", "Coerced to numeric with invalid values set to NaN"),
        (schema.datetime_columns, lambda s: pd.to_datetime(s, errors="coerce"), "Unparseable datetime values in '{}'", "Coerced to datetime with invalid values set to NaT"),
    )
    for cols, converter, issue_tpl, action in specs:
        for col in cols:
            if col not in result.columns:
                continue
            series = as_series(result, col)
            coerced = converter(series)
            result[col] = coerced
            if (newly_na := max(0, to_int(coerced.isna().sum()) - to_int(series.isna().sum()))) > 0:
                audit.add("coerce_types", issue_tpl.format(col), action, newly_na)
    for col in schema.binary_flags:
        if col not in result.columns:
            continue
        series = as_series(result, col)
        is_num = pd.api.types.is_numeric_dtype(series.dtype)
        if pd.api.types.is_bool_dtype(series.dtype):
            coerced = series.astype("float64")
        elif is_num:
            coerced = to_numeric_series(series).astype("float64")
        else:
            tokens = series.astype(str).str.strip().str.lower()
            coerced = tokens.where(~series.isna() & ~tokens.isin(missing_tokens), other=np.nan).map(binary_map).astype("float64")
        newly_na = max(0, to_int(coerced.isna().sum()) - to_int(series.isna().sum()))
        result[col] = coerced
        if newly_na > 0 or not is_num:
            audit.add("coerce_types", f"Unstandardized binary values in '{col}'", "Mapped binary values to 0/1 numeric representation", max(newly_na, to_int(series.notna().sum())))
    return result


def _validate_numeric_ranges(result: pd.DataFrame, schema: DatasetSchema, audit: CleaningAudit) -> pd.DataFrame:
    for col in schema.numeric_columns:
        if col not in result.columns or not pd.api.types.is_numeric_dtype(as_series(result, col).dtype):
            continue
        series = as_series(result, col)
        if (inf_count := to_int(np.isinf(series.to_numpy(dtype=float, na_value=np.nan)).sum())) > 0:
            result[col] = series.replace([np.inf, -np.inf], np.nan)
            audit.add("validate_numeric_ranges", f"Infinite values detected in '{col}'", "Replaced +/-inf with NaN", inf_count)
    return result


def _impute_column_group(
    result: pd.DataFrame,
    cols: tuple[str, ...],
    target: str,
    audit: CleaningAudit,
    kind: str,
    fallback_label: str,
) -> None:
    for col in cols:
        if col not in result.columns or col == target:
            continue
        series = as_series(result, col)
        if (n_miss := to_int(series.isna().sum())) <= 0:
            continue
        if kind == "text":
            if not (pd.api.types.is_string_dtype(series.dtype) or pd.api.types.is_object_dtype(series.dtype)):
                series = series.astype("object")
            result[col] = series.fillna(fallback_label)
            issue, action = f"Missing categorical or text values in '{col}'", f"Filled missing values with '{fallback_label}'"
        elif kind == "numeric":
            non_null = series.dropna()
            fill_val = to_float(non_null.median()) if not non_null.empty else 0.0
            result[col] = series.fillna(fill_val)
            issue, action = f"Missing numeric values in '{col}'", f"Imputed missing values with median ({fill_val:.4g})"
        else:
            non_null = series.dropna()
            fill_bin = round(to_float(non_null.mode().iloc[0])) if not non_null.empty else 0
            result[col] = series.fillna(fill_bin)
            issue, action = f"Missing binary flag values in '{col}'", f"Imputed missing values with mode ({fill_bin})"
        audit.add("handle_missing", issue, action, n_miss)


def _handle_missing_and_duplicates(
    result: pd.DataFrame,
    schema: DatasetSchema,
    audit: CleaningAudit,
    fallback_label: str,
) -> pd.DataFrame:
    if is_identified(schema.target_column, result):
        missing_target = as_series(result, schema.target_column).isna()
        if (dropped := to_int(missing_target.sum())) > 0:
            result = result.loc[~missing_target].copy()
            audit.add("handle_missing", f"Missing target values in '{schema.target_column}'", "Dropped rows with missing target", dropped)
        if result.empty:
            raise EmptyDataError(f"No rows remain after dropping missing target '{schema.target_column}'")
    for cols, kind in (
        (schema.categorical + schema.text_columns + schema.unidentified_columns, "text"),
        (schema.numeric_columns, "numeric"),
        (schema.binary_flags, "binary"),
    ):
        _impute_column_group(result, cols, schema.target_column, audit, kind, fallback_label)
    before_dedup = len(result)
    result = result.drop_duplicates().copy()
    if (dedup_dropped := before_dedup - len(result)) > 0:
        audit.add("deduplicate", "Exact duplicate rows detected", "Dropped duplicate rows", dedup_dropped)
    if result.empty:
        raise EmptyDataError("No rows remain after deduplication")
    return result


def _cast_discrete(series: pd.Series) -> pd.Series:
    num = to_numeric_series(series).round()
    return num.astype("Int64" if bool(num.isna().any()) else _compact_int_dtype(num))


def _cast_binary(series: pd.Series) -> pd.Series:
    num = to_numeric_series(series).round()
    return num.astype("Int8" if bool(num.isna().any()) else "int8")


def _finalize_dtypes(result: pd.DataFrame, schema: DatasetSchema, audit: CleaningAudit) -> pd.DataFrame:
    casts: tuple[tuple[tuple[str, ...], Callable[[pd.Series], pd.Series]], ...] = (
        (schema.categorical, lambda s: s.astype("category")),
        (schema.numeric_continuous, lambda s: to_numeric_series(s).astype("float64")),
        (schema.numeric_discrete, _cast_discrete),
        (schema.binary_flags, _cast_binary),
    )
    cast_count = 0
    for cols, caster in casts:
        for col in cols:
            if col in result.columns:
                result[col] = caster(as_series(result, col))
                cast_count += 1
    result = result.reset_index(drop=True)
    if cast_count > 0:
        audit.add("finalize_dtypes", "Unoptimized or mixed column dtypes", f"Finalized dtypes across {cast_count} columns and reset index", len(result))
    return result


def clean_dataset(
    df: pd.DataFrame,
    target_column: str | None = None,
    missing_tokens: frozenset[str] = DEFAULT_MISSING_TOKENS,
    binary_map: Mapping[str, int] = DEFAULT_BINARY_MAP,
    fallback_label: str = UNIDENTIFIED,
    on_step: Callable[[str], None] | None = None,
) -> CleaningResult:
    if df.empty or len(df.columns) == 0:
        raise EmptyDataError("Cannot clean an empty DataFrame")
    tick: Callable[[str], None] = on_step or (lambda _: None)
    rows_before, memory_mb_before = len(df), _memory_usage_mb(df)
    initial = infer_schema(df, target_column=target_column, missing_tokens=missing_tokens, resolve_driver_ranks=False)
    audit, cleaned = CleaningAudit(), df.copy()
    steps: tuple[tuple[str, Callable[[pd.DataFrame], pd.DataFrame]], ...] = (
        ("Normalizing text columns...", lambda d: _normalize_text_columns(d, initial, audit, missing_tokens)),
        ("Coercing column types...", lambda d: _coerce_column_types(d, initial, audit, binary_map, missing_tokens)),
        ("Validating numeric ranges...", lambda d: _validate_numeric_ranges(d, initial, audit)),
        ("Handling missing values and duplicates...", lambda d: _handle_missing_and_duplicates(d, initial, audit, fallback_label)),
        ("Finalizing dtypes...", lambda d: _finalize_dtypes(d, initial, audit)),
    )
    for label, fn in steps:
        tick(label)
        cleaned = fn(cleaned)
    return CleaningResult(cleaned, audit, resolve_drivers(cleaned, initial), rows_before, len(cleaned), memory_mb_before, _memory_usage_mb(cleaned))
