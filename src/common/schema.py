import math
from dataclasses import dataclass, replace
from typing import cast

import numpy as np
import pandas as pd
from scipy import stats

from src.common.validation import (
    DEFAULT_BINARY_MAP,
    DEFAULT_MISSING_TOKENS,
    UNIDENTIFIED,
    as_series,
    is_identified,
    to_float,
    to_numeric_series,
)


@dataclass(frozen=True)
class ColumnProfile:
    name: str
    kind: str
    role: str
    dtype: str
    nunique: int
    null_count: int
    null_pct: float


@dataclass(frozen=True)
class DatasetSchema:
    numeric_continuous: tuple[str, ...]
    numeric_discrete: tuple[str, ...]
    binary_flags: tuple[str, ...]
    categorical: tuple[str, ...]
    datetime_columns: tuple[str, ...]
    text_columns: tuple[str, ...]
    unidentified_columns: tuple[str, ...]
    target_column: str
    target_kind: str
    primary_driver: str
    secondary_driver: str
    primary_subgroup: str
    profiles: tuple[ColumnProfile, ...]

    @property
    def numeric_columns(self) -> tuple[str, ...]:
        return self.numeric_continuous + self.numeric_discrete

    @property
    def binary_columns(self) -> tuple[str, ...]:
        return self.binary_flags

    @property
    def feature_binary_flags(self) -> tuple[str, ...]:
        return tuple(c for c in self.binary_flags if c != self.target_column)

    @property
    def categorical_and_flags(self) -> tuple[str, ...]:
        return self.categorical + self.binary_flags

    @property
    def all_feature_columns(self) -> tuple[str, ...]:
        ordered = (
            self.numeric_continuous
            + self.numeric_discrete
            + self.binary_flags
            + self.categorical
            + self.datetime_columns
            + self.text_columns
        )
        return tuple(col for col in ordered if col != self.target_column)


def series_to_text(
    series: pd.Series,
    missing_tokens: frozenset[str] = DEFAULT_MISSING_TOKENS,
) -> pd.Series:
    text = series.astype("string").str.strip()
    lower = text.str.lower()
    return text.mask(text.isna() | (text == "") | lower.isin(missing_tokens))


def series_to_float(
    series: pd.Series,
    binary_map: dict[str, int] = DEFAULT_BINARY_MAP,
) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float)
    if pd.api.types.is_numeric_dtype(series):
        return to_numeric_series(series).astype(float)
    cleaned = series_to_text(series).str.lower()
    mapped = cleaned.map(binary_map)
    if int(mapped.notna().sum()) >= max(1, int(cleaned.notna().sum() * 0.8)):
        return to_numeric_series(mapped).astype(float)
    return to_numeric_series(cleaned).astype(float)


def _classify_numeric(vals: pd.Series, nunique: int, max_cat: int, is_int: bool = False) -> str:
    if nunique <= 1:
        return "unidentified"
    if nunique == 2:
        return "binary"
    if nunique <= max_cat and (is_int or bool((vals % 1 == 0).all())):
        return "numeric_discrete"
    return "numeric_continuous"


def _classify_non_numeric(
    series: pd.Series,
    max_cat: int,
    missing_tokens: frozenset[str],
) -> str:
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    non_null = series_to_text(series, missing_tokens).dropna()
    if non_null.empty:
        return "unidentified"
    lowered = non_null.str.lower()
    if lowered.isin(DEFAULT_BINARY_MAP).all() and int(lowered.nunique()) <= 2:
        return "binary"
    num_vals = to_numeric_series(non_null)
    if float(num_vals.notna().mean()) >= 0.9:
        clean_nums = num_vals.dropna()
        return _classify_numeric(clean_nums, int(clean_nums.nunique()), max_cat)
    nu = int(non_null.nunique())
    if float(non_null.str.len().mean()) > 48.0 and nu > max_cat:
        return "text"
    return "categorical" if nu <= max(max_cat * 4, 80) else "text"


def _inspect_column(
    series: pd.Series,
    max_cat: int,
    missing_tokens: frozenset[str],
) -> tuple[str, int, int]:
    null_count = int(series.isna().sum())
    if pd.api.types.is_bool_dtype(series):
        nu = int(series.dropna().nunique())
        return ("binary" if nu == 2 else "unidentified"), nu, null_count
    if pd.api.types.is_numeric_dtype(series):
        vals = to_numeric_series(series).dropna()
        if vals.empty:
            return "unidentified", 0, null_count
        nu = int(vals.nunique())
        return (
            _classify_numeric(vals, nu, max_cat, pd.api.types.is_integer_dtype(series)),
            nu,
            null_count,
        )
    return (
        _classify_non_numeric(series, max_cat, missing_tokens),
        int(series.nunique(dropna=True)),
        null_count,
    )


def _abs_spearman(s1: pd.Series, s2: pd.Series) -> float | None:
    a = to_numeric_series(s1).to_numpy(dtype=float)
    b = to_numeric_series(s2).to_numpy(dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 3:
        return None
    av, bv = a[mask], b[mask]
    if av.min() == av.max() or bv.min() == bv.max():
        return None
    corr = to_float(stats.spearmanr(av, bv)[0], float("nan"))
    return None if math.isnan(corr) else abs(corr)


def _select_target(
    df: pd.DataFrame,
    kinds: dict[str, str],
    nuniq_map: dict[str, int],
    target_column: str | None,
) -> tuple[str, str]:
    if target_column is not None and target_column in df.columns:
        return target_column, kinds.get(target_column, "unidentified")
    for kind in ("binary", "numeric_continuous", "numeric_discrete", "categorical"):
        cands = [col for col, k in kinds.items() if k == kind]
        if not cands:
            continue
        if kind == "binary":
            return max(
                cands, key=lambda c: to_float(series_to_float(as_series(df, c)).std(), 0.0)
            ), kind
        if kind in {"numeric_continuous", "numeric_discrete"}:
            return max(
                cands, key=lambda c: to_float(to_numeric_series(as_series(df, c)).var(), 0.0)
            ), kind
        return max(cands, key=lambda c: nuniq_map[c]), kind
    return UNIDENTIFIED, "unidentified"


def _select_subgroup(
    kinds: dict[str, str],
    nuniq_map: dict[str, int],
    target: str,
) -> str:
    cands = [c for c, k in kinds.items() if k in {"categorical", "binary"} and c != target]
    if not cands:
        return UNIDENTIFIED
    preferred = [c for c in cands if 2 <= nuniq_map[c] <= 20]
    return max(preferred or cands, key=lambda c: nuniq_map[c])


def resolve_drivers(df: pd.DataFrame, schema: DatasetSchema) -> DatasetSchema:
    target = schema.target_column
    candidates = [c for c in schema.numeric_columns + schema.binary_flags if c != target]
    if not candidates:
        return schema
    scored: list[tuple[float, str]] = []
    if is_identified(target, df):
        t_series = series_to_float(as_series(df, target))
        for col in candidates:
            corr = _abs_spearman(series_to_float(as_series(df, col)), t_series)
            if corr is not None:
                scored.append((corr, col))
    if not scored:
        scored = [
            (to_float(series_to_float(as_series(df, c)).var(), 0.0), c) for c in candidates
        ]
    ordered = [col for _, col in sorted(scored, key=lambda item: item[0], reverse=True)]
    return replace(
        schema,
        primary_driver=ordered[0] if len(ordered) >= 1 else UNIDENTIFIED,
        secondary_driver=ordered[1] if len(ordered) >= 2 else UNIDENTIFIED,
    )


def extract_binary_target(
    df: pd.DataFrame,
    target_column: str,
    binary_map: dict[str, int] = DEFAULT_BINARY_MAP,
) -> pd.Series:
    return series_to_float(as_series(df, target_column), binary_map=binary_map)


def infer_schema(
    df: pd.DataFrame,
    target_column: str | None = None,
    max_categorical_nunique: int = 20,
    missing_tokens: frozenset[str] = DEFAULT_MISSING_TOKENS,
    resolve_driver_ranks: bool = True,
) -> DatasetSchema:
    kinds: dict[str, str] = {}
    nuniq_map: dict[str, int] = {}
    null_map: dict[str, int] = {}
    for col in df.columns:
        name = str(col)
        kind, nu, nc = _inspect_column(
            as_series(df, name), max_categorical_nunique, missing_tokens
        )
        kinds[name], nuniq_map[name], null_map[name] = kind, nu, nc
    target, target_kind = _select_target(df, kinds, nuniq_map, target_column)
    subgroup = _select_subgroup(kinds, nuniq_map, target)
    n_rows = max(1, len(df))
    profiles = tuple(
        ColumnProfile(
            name=c,
            kind=kinds[c],
            role="target" if c == target else ("subgroup" if c == subgroup else "feature"),
            dtype=str(as_series(df, c).dtype),
            nunique=nuniq_map[c],
            null_count=null_map[c],
            null_pct=float(null_map[c] / n_rows),
        )
        for c in kinds
    )
    def by_kind(k: str) -> tuple[str, ...]:
        return tuple(c for c, ck in kinds.items() if ck == k)
    schema = DatasetSchema(
        numeric_continuous=by_kind("numeric_continuous"),
        numeric_discrete=by_kind("numeric_discrete"),
        binary_flags=by_kind("binary"),
        categorical=by_kind("categorical"),
        datetime_columns=by_kind("datetime"),
        text_columns=by_kind("text"),
        unidentified_columns=by_kind("unidentified"),
        target_column=target,
        target_kind=target_kind,
        primary_driver=UNIDENTIFIED,
        secondary_driver=UNIDENTIFIED,
        primary_subgroup=subgroup,
        profiles=cast(tuple[ColumnProfile, ...], profiles),
    )
    return resolve_drivers(df, schema) if resolve_driver_ranks else schema
