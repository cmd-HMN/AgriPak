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
        target = extract_binary_target(df, target_col)
        pos = driver_series.loc[target == 1].dropna()
        if not pos.empty:
            return float(pos.median())
    return float(driver_vals.median())


def engineer_features(
    df: pd.DataFrame, schema: DatasetSchema | None = None
) -> EngineeredFeaturesResult:
    require_non_empty(df, "df")
    active = resolve_drivers(df, schema or infer_schema(df))
    driver = active.primary_driver
    binary_cols = [
        c
        for c in active.binary_columns
        if c in df.columns and c != active.target_column
    ]
    threshold = _infer_risk_floor(df, driver, active.target_column)
    sig_col, def_col = "binary_signal_sum", "driver_deficit"
    dz_col, ds_col = "deficit_x_zero_signal", "driver_x_signal_sum"
    work = df.copy()
    if binary_cols:
        mat = pd.DataFrame(
            {c: series_to_float(as_series(work, c)).fillna(0.0) for c in binary_cols},
            index=work.index,
        )
        sig_sum = mat.sum(axis=1).astype(float)
    else:
        sig_sum = pd.Series(0.0, index=work.index, dtype=float)
    work[sig_col] = sig_sum
    if driver == UNIDENTIFIED or driver not in work.columns:
        deficit = pd.Series(0.0, index=work.index, dtype=float)
        driver_vals = pd.Series(0.0, index=work.index, dtype=float)
    else:
        raw_driver = to_numeric_series(as_series(work, driver))
        deficit = pd.Series(
            np.maximum(0.0, threshold - raw_driver.fillna(threshold)),
            index=work.index,
            dtype=float,
        )
        driver_vals = raw_driver.fillna(0.0).astype(float)
    work[def_col] = deficit
    work[dz_col] = (deficit * (sig_sum == 0.0).astype(float)).astype(float)
    work[ds_col] = (driver_vals * sig_sum).astype(float)
    return EngineeredFeaturesResult(
        df=work,
        engineered_cols=[sig_col, def_col, dz_col, ds_col],
        binary_signal_cols=binary_cols,
        primary_driver=driver,
        risk_floor_threshold=threshold,
        signal_sum_col=sig_col,
        deficit_col=def_col,
        deficit_x_zero_col=dz_col,
        driver_x_sum_col=ds_col,
    )


def _score_spearman(
    df: pd.DataFrame, col: str, target: pd.Series, is_binary: bool
) -> float:
    s = as_series(df, col)
    series = series_to_float(s) if is_binary else to_numeric_series(s)
    tbl = compute_spearman_with_target(pd.DataFrame({col: series}), [col], target)
    return 0.0 if tbl.empty else float(tbl["spearman_rho"].iloc[0])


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
    eng_cols: list[str],
    target_col: str,
    group: str,
    target: pd.Series,
    min_spearman: float,
    min_cramers_v: float,
) -> tuple[list[str], list[str], list[dict[str, object]]]:
    kept: list[str] = []
    dropped: list[str] = []
    rows: list[dict[str, object]] = []
    for col in cols:
        if col not in df.columns or col in eng_cols or col == target_col:
            continue
        if group == "categorical":
            score = compute_cramers_v(series_to_text(as_series(df, col)), target)
            keep = score >= min_cramers_v
            metric = "cramers_v"
            reason = (
                f"cramers_v={score:.4f} >= {min_cramers_v:.2f}"
                if keep
                else f"noise: cramers_v={score:.4f} < {min_cramers_v:.2f}"
            )
        else:
            score = _score_spearman(df, col, target, is_binary=(group == "binary"))
            keep = abs(score) >= min_spearman
            metric = "spearman"
            reason = (
                f"|spearman|={abs(score):.4f} >= {min_spearman:.2f}"
                if keep
                else f"noise: |spearman|={abs(score):.4f} < {min_spearman:.2f}"
            )
        rows.append(
            _manifest_row(col, "keep" if keep else "drop", group, metric, score, reason)
        )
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
    eng_cols = [c for c in (engineered_cols or []) if c in df.columns]
    if not active.target_column or active.target_column not in df.columns:
        num = [c for c in active.numeric_columns if c in df.columns]
        bin_c = [c for c in active.binary_columns if c in df.columns]
        cat = [c for c in active.categorical if c in df.columns]
        raw_keep = num + bin_c + cat
        rows = [
            _manifest_row(c, "keep", "raw", "none", 0.0, "no_target_fallback")
            for c in raw_keep + eng_cols
        ]
        return FeatureSelectionResult(
            raw_keep + eng_cols, [], num, bin_c, cat, eng_cols, pd.DataFrame(rows)
        )
    target = extract_binary_target(df, active.target_column)
    sel_num, drop_num, r_num = _score_group(
        df,
        list(active.numeric_columns),
        eng_cols,
        active.target_column,
        "numeric",
        target,
        min_spearman,
        min_cramers_v,
    )
    sel_bin, drop_bin, r_bin = _score_group(
        df,
        list(active.binary_columns),
        eng_cols,
        active.target_column,
        "binary",
        target,
        min_spearman,
        min_cramers_v,
    )
    sel_cat, drop_cat, r_cat = _score_group(
        df,
        list(active.categorical),
        eng_cols,
        active.target_column,
        "categorical",
        target,
        min_spearman,
        min_cramers_v,
    )
    r_eng = [
        _manifest_row(
            c,
            "keep",
            "engineered",
            "spearman",
            _score_spearman(df, c, target, False),
            "domain_engineered_feature",
        )
        for c in eng_cols
    ]
    r_unid = [
        _manifest_row(
            c,
            "drop",
            "unidentified",
            "constant_or_unidentified",
            0.0,
            "noise: constant or unidentified",
        )
        for c in active.unidentified_columns
        if c in df.columns and c not in eng_cols and c != active.target_column
    ]
    drop_unid = [str(r["feature"]) for r in r_unid]
    return FeatureSelectionResult(
        selected_features=sel_num + sel_bin + sel_cat + eng_cols,
        dropped_features=drop_num + drop_bin + drop_cat + drop_unid,
        selected_numeric=sel_num,
        selected_binary=sel_bin,
        selected_categorical=sel_cat,
        selected_engineered=eng_cols,
        manifest=pd.DataFrame(r_num + r_bin + r_cat + r_unid + r_eng),
    )
