import math

import numpy as np
import pandas as pd
from scipy import stats

from src.common.validation import as_series, to_float, to_numeric_series


def compute_cramers_v_with_pvalue(
    left: pd.Series, right: pd.Series
) -> tuple[float, float]:
    if not left.index.equals(right.index):
        right = right.reindex(left.index)
    l_codes, l_uniques = pd.factorize(left.astype(str), sort=False)
    r_codes, r_uniques = pd.factorize(right.astype(str), sort=False)
    n_l, n_r = len(l_uniques), len(r_uniques)
    if n_l < 2 or n_r < 2 or len(l_codes) == 0:
        return 0.0, 1.0
    table = np.bincount(l_codes * n_r + r_codes, minlength=n_l * n_r).reshape(n_l, n_r)
    chi2_res = stats.chi2_contingency(table, correction=False)
    chi2, pval = to_float(chi2_res[0], 0.0), to_float(chi2_res[1], 1.0)
    denom = float(len(l_codes)) * float(min(n_l - 1, n_r - 1))
    if denom <= 0.0:
        return 0.0, 1.0
    return min(1.0, float(math.sqrt(max(0.0, chi2 / denom)))), pval


def compute_cramers_v(left: pd.Series, right: pd.Series) -> float:
    return compute_cramers_v_with_pvalue(left, right)[0]


def spearman_pair(
    x: pd.Series | np.ndarray, y: pd.Series | np.ndarray
) -> tuple[int, float, float] | None:
    x_arr = (
        np.asarray(x, dtype=float)
        if isinstance(x, np.ndarray)
        else to_numeric_series(x).to_numpy(dtype=float)
    )
    y_arr = (
        np.asarray(y, dtype=float)
        if isinstance(y, np.ndarray)
        else to_numeric_series(y).to_numpy(dtype=float)
    )
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    n = int(mask.sum())
    if n < 3:
        return None
    xv, yv = x_arr[mask], y_arr[mask]
    if xv.min() == xv.max() or yv.min() == yv.max():
        return None
    res = stats.spearmanr(xv, yv)
    rho = to_float(res[0], float("nan"))
    if math.isnan(rho):
        return None
    return n, rho, to_float(res[1], 1.0)


def compute_spearman_with_target(
    df: pd.DataFrame,
    cols: list[str],
    target_series: pd.Series,
) -> pd.DataFrame:
    aligned = (
        target_series
        if df.index.equals(target_series.index)
        else target_series.reindex(df.index)
    )
    y_arr = to_numeric_series(aligned).to_numpy(dtype=float)
    rows: list[dict[str, object]] = []
    for col in cols:
        if col not in df.columns:
            continue
        pair = spearman_pair(as_series(df, col), y_arr)
        if pair is None:
            continue
        n, rho, p_value = pair
        rows.append(
            {
                "column": col,
                "n": n,
                "spearman_rho": rho,
                "abs_spearman": abs(rho),
                "p_value": p_value,
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=["column", "n", "spearman_rho", "abs_spearman", "p_value"]
        )
    return (
        pd.DataFrame(rows)
        .sort_values("abs_spearman", ascending=False)
        .reset_index(drop=True)
    )
