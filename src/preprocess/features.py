from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.common.schema import (
    DatasetSchema,
    extract_binary_target,
    infer_schema,
    resolve_drivers,
    series_to_float,
    series_to_text,
)
from src.common.stats import compute_cramers_v, compute_spearman_with_target
from src.common.validation import (
    UNIDENTIFIED,
    as_series,
    require_non_empty,
    to_numeric_series,
)


@dataclass(frozen=True)
class EngineeredFeaturesResult:
    df: pd.DataFrame
    engineered_cols: list[str]
    binary_signal_cols: list[str]
    primary_driver: str
    risk_floor_threshold: float
    signal_sum_col: str
    deficit_col: str
    deficit_x_zero_col: str
    driver_x_sum_col: str


@dataclass(frozen=True)
class FeatureSelectionResult:
    selected_features: list[str]
    dropped_features: list[str]
    selected_numeric: list[str]
    selected_binary: list[str]
    selected_categorical: list[str]
    selected_engineered: list[str]
    manifest: pd.DataFrame


def resolve_active_schema(df: pd.DataFrame, schema: DatasetSchema | None) -> DatasetSchema:
    if schema is not None and schema.primary_driver != UNIDENTIFIED:
        return schema
    return resolve_drivers(df, schema or infer_schema(df))


def _infer_risk_floor(
    df: pd.DataFrame, primary_driver: str, target_col: str | None
) -> float:
    if primary_driver == UNIDENTIFIED or primary_driver not in df.columns:
        return 0.0
    driver_series = to_numeric_series(as_series(df, primary_driver))
    driver_vals = driver_series.dropna()
    if driver_vals.empty:
        return 0.0
    if target_col and target_col in df.columns:
        pos = driver_series.loc[extract_binary_target(df, target_col) == 1].dropna()
        if not pos.empty:
            return float(pos.median())
    return float(driver_vals.median())


def engineer_features(
    df: pd.DataFrame, schema: DatasetSchema | None = None
) -> EngineeredFeaturesResult:
    require_non_empty(df, "df")
    active = resolve_active_schema(df, schema)
    driver = active.primary_driver
    binary_cols = [c for c in active.binary_columns if c in df.columns and c != active.target_column]
    threshold = _infer_risk_floor(df, driver, active.target_column)
    sig_col, def_col, dz_col, ds_col = (
        "binary_signal_sum",
        "driver_deficit",
        "deficit_x_zero_signal",
        "driver_x_signal_sum",
    )
    work = df.copy()
    zeros = pd.Series(0.0, index=work.index, dtype=float)
    if binary_cols:
        arrays = [series_to_float(as_series(work, c)).fillna(0.0).to_numpy(dtype=float) for c in binary_cols]
        sig_sum = pd.Series(np.sum(arrays, axis=0), index=work.index, dtype=float)
    else:
        sig_sum = zeros.copy()
    work[sig_col] = sig_sum
    if driver == UNIDENTIFIED or driver not in work.columns:
        deficit, driver_vals = zeros.copy(), zeros.copy()
    else:
        raw_driver = to_numeric_series(as_series(work, driver))
        deficit = pd.Series(np.maximum(0.0, threshold - raw_driver.fillna(threshold)), index=work.index, dtype=float)
        driver_vals = raw_driver.fillna(0.0).astype(float)
    work[def_col] = deficit
    work[dz_col] = (deficit * (sig_sum == 0.0).astype(float)).astype(float)
    work[ds_col] = (driver_vals * sig_sum).astype(float)
    return EngineeredFeaturesResult(
        work, [sig_col, def_col, dz_col, ds_col], binary_cols, driver, threshold, sig_col, def_col, dz_col, ds_col
    )


def _manifest_row(
    feature: str, decision: str, group: str, metric: str, value: float, reason: str
) -> dict[str, object]:
    return {
        "feature": feature,
        "decision": decision,
        "group": group,
        "signal_metric": metric,
        "signal_value": round(float(value), 4),
        "reason": reason,
    }


def _score_group(
    df: pd.DataFrame,
    cols: list[str],
    group: str,
    target: pd.Series,
    rho_map: dict[str, float],
    min_spearman: float,
    min_cramers_v: float,
) -> tuple[list[str], list[str], list[dict[str, object]]]:
    kept, dropped, rows = [], [], []
    is_cat = group == "categorical"
    metric, label, thresh = ("cramers_v", "cramers_v", min_cramers_v) if is_cat else ("spearman", "|spearman|", min_spearman)
    for col in cols:
        score = compute_cramers_v(series_to_text(as_series(df, col)), target) if is_cat else rho_map.get(col, 0.0)
        val = score if is_cat else abs(score)
        keep = val >= thresh
        reason = f"{'' if keep else 'noise: '}{label}={val:.4f} {'>=' if keep else '<'} {thresh:.2f}"
        rows.append(_manifest_row(col, "keep" if keep else "drop", group, metric, score, reason))
        (kept if keep else dropped).append(col)
    return kept, dropped, rows


def select_features(
    df: pd.DataFrame,
    schema: DatasetSchema | None = None,
    engineered_cols: list[str] | None = None,
    min_spearman: float = 0.03,
    min_cramers_v: float = 0.05,
) -> FeatureSelectionResult:
    require_non_empty(df, "df")
    active = schema or infer_schema(df)
    tc = active.target_column
    eng_cols = [c for c in (engineered_cols or []) if c in df.columns]
    eng_set = set(eng_cols)
    if not tc or tc not in df.columns:
        num = [c for c in active.numeric_columns if c in df.columns]
        bin_c = [c for c in active.binary_columns if c in df.columns]
        cat = [c for c in active.categorical if c in df.columns]
        selected = num + bin_c + cat + eng_cols
        rows = [_manifest_row(c, "keep", "raw", "none", 0.0, "no_target_fallback") for c in selected]
        return FeatureSelectionResult(selected, [], num, bin_c, cat, eng_cols, pd.DataFrame(rows))
    num_cands = [c for c in active.numeric_columns if c in df.columns and c not in eng_set and c != tc]
    bin_cands = [c for c in active.binary_columns if c in df.columns and c not in eng_set and c != tc]
    cat_cands = [c for c in active.categorical if c in df.columns and c not in eng_set and c != tc]
    target = extract_binary_target(df, tc)
    sp_data: dict[str, pd.Series] = {
        **{c: to_numeric_series(as_series(df, c)) for c in num_cands + eng_cols},
        **{c: series_to_float(as_series(df, c)) for c in bin_cands},
    }
    sp_tbl = compute_spearman_with_target(pd.DataFrame(sp_data, index=df.index), list(sp_data), target) if sp_data else pd.DataFrame()
    rho_map = {str(col): float(val) for col, val in zip(sp_tbl["column"], sp_tbl["spearman_rho"])} if not sp_tbl.empty else {}
    sel_num, drop_num, r_num = _score_group(df, num_cands, "numeric", target, rho_map, min_spearman, min_cramers_v)
    sel_bin, drop_bin, r_bin = _score_group(df, bin_cands, "binary", target, rho_map, min_spearman, min_cramers_v)
    sel_cat, drop_cat, r_cat = _score_group(df, cat_cands, "categorical", target, rho_map, min_spearman, min_cramers_v)
    r_eng = [_manifest_row(c, "keep", "engineered", "spearman", rho_map.get(c, 0.0), "domain_engineered_feature") for c in eng_cols]
    r_unid = [
        _manifest_row(c, "drop", "unidentified", "constant_or_unidentified", 0.0, "noise: constant or unidentified")
        for c in active.unidentified_columns
        if c in df.columns and c not in eng_set and c != tc
    ]
    return FeatureSelectionResult(
        sel_num + sel_bin + sel_cat + eng_cols,
        drop_num + drop_bin + drop_cat + [str(r["feature"]) for r in r_unid],
        sel_num,
        sel_bin,
        sel_cat,
        eng_cols,
        pd.DataFrame(r_num + r_bin + r_cat + r_unid + r_eng),
    )
