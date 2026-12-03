from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from src.common.errors import AnalysisError
from src.common.schema import (
    UNIDENTIFIED,
    DatasetSchema,
    is_identified,
    resolve_drivers,
)
from src.common.stats import compute_cramers_v_with_pvalue
from src.common.validation import (
    DEFAULT_MISSING_TOKENS,
    as_series,
    to_float,
    to_numeric_series,
)


@dataclass(frozen=True)
class QualityAuditResult:
    column_summary: pd.DataFrame
    duplicate_count: int
    text_hygiene: pd.DataFrame
    memory_mb: float


@dataclass(frozen=True)
class CombinationResult:
    total_combos: int
    top_risky: pd.DataFrame
    top_protective: pd.DataFrame
    top_synergy: pd.DataFrame
    replication_table: pd.DataFrame
    replication_rate: float


@dataclass(frozen=True)
class AnalysisBundle:
    schema: DatasetSchema
    row_count: int
    col_count: int
    base_rate: float | None
    min_n: int
    quality_audit: QualityAuditResult
    numeric_describe: pd.DataFrame
    numeric_shape: pd.DataFrame
    categorical_counts: dict[str, pd.DataFrame]
    target_rates_by_group: dict[str, pd.DataFrame]
    mann_whitney: pd.DataFrame
    spearman_matrix: pd.DataFrame
    ranked_target_spearman: pd.DataFrame
    decile_curves: dict[str, pd.DataFrame]
    combinations: CombinationResult
    subgroup_surfaces: dict[str, pd.DataFrame]
    kruskal_wallis: pd.DataFrame
    target_cramers_v: pd.DataFrame
    pairwise_cramers_v: pd.DataFrame
    leakage_table: pd.DataFrame
    flagged_leakage_columns: tuple[str, ...]
    synthetic_notes: tuple[str, ...]


def compute_min_subgroup_size(
    row_count: int, min_floor: int = 20, fraction: float = 0.01
) -> int:
    floor_val = max(1, int(min_floor))
    return floor_val if row_count <= 0 else max(floor_val, math.ceil(float(row_count) * max(0.0, float(fraction))))


def get_drivers(schema: DatasetSchema, df: pd.DataFrame | None = None) -> list[str]:
    return [c for c in (schema.primary_driver, schema.secondary_driver) if is_identified(c, df)]


def _txt(v: Any) -> pd.Series:
    return cast(pd.Series, v).astype("object").fillna(UNIDENTIFIED).astype(str)


def _frame(rows: Sequence[Any], cols: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=pd.Index(cols))


def _is_text(s: pd.Series) -> bool:
    return bool(
        pd.api.types.is_string_dtype(s)
        or s.dtype == object
        or isinstance(s.dtype, pd.CategoricalDtype)
    )


def _driver_pair(schema: DatasetSchema, df: pd.DataFrame | None = None) -> tuple[str, str]:
    if is_identified(schema.primary_driver) and is_identified(schema.secondary_driver):
        return schema.primary_driver, schema.secondary_driver
    if df is not None:
        r = resolve_drivers(df, schema)
        if is_identified(r.primary_driver) or is_identified(r.secondary_driver):
            return r.primary_driver, r.secondary_driver
    nc = schema.numeric_columns
    return nc[0] if nc else UNIDENTIFIED, nc[1] if len(nc) > 1 else UNIDENTIFIED


def _target_series(df: pd.DataFrame, target_col: str) -> pd.Series | None:
    if not is_identified(target_col) or target_col not in df.columns:
        return None
    t = to_numeric_series(as_series(df, target_col))
    return t if int(t.dropna().nunique()) >= 2 else None


def _binary_target(df: pd.DataFrame, target_col: str) -> tuple[pd.Series, float, float] | None:
    t = _target_series(df, target_col)
    if t is None:
        return None
    u = sorted(float(v) for v in t.dropna().unique())
    return (t, u[0], u[1]) if len(u) == 2 else None


def _bh_fdr(p_values: Sequence[float]) -> list[float]:
    if not p_values:
        return []
    arr = np.clip(np.asarray(p_values, dtype=float), 0.0, 1.0)
    return [float(v) for v in stats.false_discovery_control(arr, method="bh")]


def _bin_assoc(s: pd.Series, n_bins: int = 4) -> pd.Series:
    if _is_text(s):
        return _txt(s)
    num = to_numeric_series(s)
    nu = int(num.dropna().nunique())
    return num.fillna(-1).astype(str) if nu <= n_bins else _txt(pd.qcut(num, q=min(n_bins, nu), duplicates="drop"))


def compute_numeric_shape_metrics(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for col in cols:
        if col not in df.columns:
            continue
        vals = to_numeric_series(as_series(df, col)).dropna()
        if vals.empty:
            continue
        q1, q3 = float(vals.quantile(0.25)), float(vals.quantile(0.75))
        iqr = q3 - q1
        outliers = int(((vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr)).sum())
        rows.append(
            {
                "column": col,
                "count": len(vals),
                "mean": float(vals.mean()),
                "std": to_float(vals.std(ddof=1), 0.0) if len(vals) > 1 else 0.0,
                "median": to_float(vals.median(), 0.0),
                "iqr": iqr,
                "min": float(vals.min()),
                "max": float(vals.max()),
                "skewness": to_float(vals.skew(), 0.0) if len(vals) > 2 else 0.0,
                "kurtosis": to_float(vals.kurt(), 0.0) if len(vals) > 3 else 0.0,
                "outlier_count": outliers,
                "outlier_pct": float(outliers / len(vals)) * 100.0,
            }
        )
    return pd.DataFrame(rows)


def audit_data_quality(
    df: pd.DataFrame,
    raw_text_df: pd.DataFrame | None = None,
    missing_tokens: frozenset[str] = DEFAULT_MISSING_TOKENS,
) -> QualityAuditResult:
    s_cols = ["column", "dtype", "non_null", "missing_count", "missing_pct", "n_unique"]
    h_cols = ["column", "whitespace_issues", "missing_token_hits", "case_variants"]
    if df.empty or len(df.columns) == 0:
        return QualityAuditResult(_frame([], s_cols), 0, _frame([], h_cols), 0.0)
    n = len(df)
    s_rows = [
        (str(c), str(s.dtype), n - (m := int(s.isna().sum())), m, m / n * 100.0, int(s.nunique(dropna=True)))
        for c in df.columns
        for s in (as_series(df, str(c)),)
    ]
    src = raw_text_df if raw_text_df is not None else df
    tokens = {str(t).strip().lower() for t in missing_tokens}
    h_rows: list[tuple[str, int, int, int]] = []
    for c in src.columns:
        s = as_series(src, str(c))
        if not _is_text(s):
            continue
        nn = s.dropna().astype(str)
        if nn.empty:
            h_rows.append((str(c), 0, 0, 0))
            continue
        st = nn.str.strip()
        lo = st.str.lower()
        h_rows.append(
            (str(c), int((nn != st).sum()), int(lo.isin(tokens).sum()), max(0, int(st.nunique()) - int(lo.nunique())))
        )
    return QualityAuditResult(
        _frame(s_rows, s_cols),
        int(df.duplicated().sum()),
        _frame(h_rows, h_cols),
        float(df.memory_usage(deep=True).sum()) / (1024.0 * 1024.0),
    )


def _categorical_summaries(df: pd.DataFrame, columns: Sequence[str]) -> dict[str, pd.DataFrame]:
    n, res = len(df), {}
    for col in columns:
        if col in df.columns:
            cnt = _txt(df[col]).value_counts(dropna=False)
            vals = cnt.to_numpy(dtype=float)
            res[col] = pd.DataFrame(
                {
                    "category": cnt.index.astype(str),
                    "count": cnt.to_numpy(dtype=int),
                    "pct": vals / n * 100.0 if n > 0 else np.zeros(len(vals)),
                }
            ).reset_index(drop=True)
    return res


def _target_rates_by_group(
    df: pd.DataFrame, group_cols: Sequence[str], target_col: str
) -> dict[str, pd.DataFrame]:
    target = _target_series(df, target_col)
    if target is None:
        return {}
    res: dict[str, pd.DataFrame] = {}
    for col in group_cols:
        if col not in df.columns or col == target_col:
            continue
        tmp = pd.DataFrame({"group": _txt(df[col]), "target": target}).dropna(subset=["target"])
        if tmp.empty:
            continue
        grp = cast(
            pd.DataFrame,
            tmp.groupby("group", observed=True)["target"]
            .agg(count="count", positive_count="sum", target_rate="mean", std="std")
            .reset_index()
            .sort_values("target_rate", ascending=False)
            .reset_index(drop=True),
        )
        grp["std"] = as_series(grp, "std").fillna(0.0)
        res[col] = grp
    return res


def _decile_target_curves(
    df: pd.DataFrame, numeric_cols: Sequence[str], target_col: str, n_bins: int = 10
) -> dict[str, pd.DataFrame]:
    target = _target_series(df, target_col)
    if target is None:
        return {}
    curves: dict[str, pd.DataFrame] = {}
    for col in numeric_cols:
        if col not in df.columns or col == target_col:
            continue
        sub = pd.DataFrame({"val": to_numeric_series(as_series(df, col)), "target": target}).dropna()
        nu = int(as_series(sub, "val").nunique())
        if len(sub) < 4 or nu < 2:
            continue
        bins = cast(pd.Series, pd.qcut(sub["val"], q=min(n_bins, nu), duplicates="drop"))
        if int(bins.nunique()) < 2:
            continue
        sub["bin"] = bins
        grp = cast(
            pd.DataFrame,
            sub.groupby("bin", observed=True)
            .agg(
                count=("target", "count"),
                mean_value=("val", "mean"),
                min_value=("val", "min"),
                max_value=("val", "max"),
                target_rate=("target", "mean"),
            )
            .reset_index(),
        )
        grp["bin_index"] = np.arange(len(grp), dtype=int)
        grp["bin_label"] = grp["bin"].astype(str)
        curves[col] = grp.drop(columns=["bin"])
    return curves


def _mann_whitney_tests(
    df: pd.DataFrame, numeric_cols: Sequence[str], target_col: str
) -> pd.DataFrame:
    cols = ["feature", "u_stat", "p_value", "p_adj_fdr", "median_neg", "median_pos", "rank_biserial"]
    parsed = _binary_target(df, target_col)
    if parsed is None:
        return _frame([], cols)
    target, neg_v, pos_v = parsed
    rows = []
    for col in numeric_cols:
        if col not in df.columns or col == target_col:
            continue
        vals = to_numeric_series(as_series(df, col))
        vals_arr = vals.to_numpy(dtype=float)
        t_arr = target.to_numpy(dtype=float)
        valid = np.isfinite(vals_arr) & np.isfinite(t_arr)
        pos_g = vals_arr[valid & (t_arr == pos_v)]
        neg_g = vals_arr[valid & (t_arr == neg_v)]
        if len(pos_g) < 2 or len(neg_g) < 2:
            continue
        mw: Any = stats.mannwhitneyu(pos_g, neg_g, alternative="two-sided")
        u, p = float(mw[0]), float(mw[1])
        rows.append((col, u, p, p, float(np.median(neg_g)), float(np.median(pos_g)), (2.0 * u) / (len(pos_g) * len(neg_g)) - 1.0))
    if not rows:
        return _frame([], cols)
    out = _frame(rows, cols)
    out["p_adj_fdr"] = _bh_fdr([float(v) for v in out["p_value"].tolist()])
    return out.sort_values("p_value", ascending=True).reset_index(drop=True)


def _spearman_matrix_and_ranked(
    df: pd.DataFrame, columns: Sequence[str], target_col: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    r_cols = ["feature", "spearman_r", "abs_spearman_r"]
    cols = [c for c in columns if c in df.columns]
    if len(cols) < 2:
        return pd.DataFrame(), _frame([], r_cols)
    num_df = pd.DataFrame({c: to_numeric_series(as_series(df, c)) for c in cols})
    valid = [c for c in num_df.columns if int(as_series(num_df, c).dropna().nunique()) > 1]
    mat = cast(pd.DataFrame, num_df[valid]).corr(method="spearman") if len(valid) >= 2 else pd.DataFrame()
    if mat.empty or not is_identified(target_col) or target_col not in mat.columns:
        return mat, _frame([], r_cols)
    s = as_series(mat, target_col).drop(index=target_col, errors="ignore").dropna()
    if s.empty:
        return mat, _frame([], r_cols)
    vals = s.to_numpy(dtype=float)
    ranked = (
        pd.DataFrame({"feature": s.index.astype(str), "spearman_r": vals, "abs_spearman_r": np.abs(vals)})
        .sort_values("abs_spearman_r", ascending=False)
        .reset_index(drop=True)
    )
    return mat, ranked


def _cramers_pair(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    if bool(x.isna().any()) or bool(y.isna().any()):
        pair = pd.DataFrame({"x": x, "y": y}).dropna()
        x, y = as_series(pair, "x"), as_series(pair, "y")
    if len(x) < 2 or int(x.nunique()) < 2 or int(y.nunique()) < 2:
        return 0.0, 1.0
    return compute_cramers_v_with_pvalue(x, y)


def _cramers_v_tables(
    df: pd.DataFrame, feature_cols: Sequence[str], target_col: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = [c for c in feature_cols if c in df.columns and c != target_col]
    t_cols = ["feature", "cramers_v", "p_value"]
    if not cols:
        return _frame([], t_cols), pd.DataFrame()
    binned = {c: _bin_assoc(as_series(df, c)) for c in cols}
    target_binned = _bin_assoc(as_series(df, target_col)) if is_identified(target_col) and target_col in df.columns else None
    t_rows = [(c, *_cramers_pair(binned[c], target_binned)) for c in cols] if target_binned is not None else []
    t_df = _frame(t_rows, t_cols).sort_values("cramers_v", ascending=False).reset_index(drop=True)
    mat = pd.DataFrame(np.eye(len(cols), dtype=float), index=pd.Index(cols), columns=pd.Index(cols))
    for i, c1 in enumerate(cols):
        for c2 in cols[i + 1 :]:
            mat.loc[c1, c2] = mat.loc[c2, c1] = _cramers_pair(binned[c1], binned[c2])[0]
    return t_df, mat


def _kruskal_wallis_grid(
    df: pd.DataFrame, numeric_cols: Sequence[str], categorical_cols: Sequence[str]
) -> pd.DataFrame:
    cols = ["numeric_col", "categorical_col", "h_stat", "p_value", "p_adj_fdr", "epsilon_sq", "n_groups", "n_total"]
    cat_indices: dict[str, list[np.ndarray]] = {}
    for cc in categorical_cols:
        if cc in df.columns:
            codes, uniques = pd.factorize(_txt(df[cc]), sort=False)
            cat_indices[cc] = [np.flatnonzero(codes == i) for i in range(len(uniques))]
    rows = []
    for nc in numeric_cols:
        if nc not in df.columns:
            continue
        vals = to_numeric_series(as_series(df, nc)).to_numpy(dtype=float)
        finite = np.isfinite(vals)
        for cc, idx_list in cat_indices.items():
            if cc == nc:
                continue
            grps = [vals[idx][finite[idx]] for idx in idx_list]
            grps = [g for g in grps if len(g) >= 2]
            if len(grps) < 2:
                continue
            kw: Any = stats.kruskal(*grps)
            h, p = float(kw[0]), float(kw[1])
            nt, k = sum(len(g) for g in grps), len(grps)
            eps = min(1.0, max(0.0, (h - k + 1.0) / (nt - k))) if nt > k else 0.0
            rows.append((nc, cc, h, p, p, eps, k, nt))
    if not rows:
        return _frame([], cols)
    out = _frame(rows, cols)
    out["p_adj_fdr"] = _bh_fdr([float(v) for v in out["p_value"].tolist()])
    return out.sort_values("epsilon_sq", ascending=False).reset_index(drop=True)


def _condition_items(
    df: pd.DataFrame, schema: DatasetSchema, min_n: int
) -> list[tuple[str, str, np.ndarray]]:
    items: list[tuple[str, str, np.ndarray]] = []
    tc = schema.target_column
    for col in schema.binary_columns:
        if col in df.columns and col != tc:
            v = to_numeric_series(as_series(df, col))
            for fv in (1, 0):
                if int((m := (v == fv).to_numpy(dtype=bool)).sum()) >= min_n:
                    items.append((col, f"{col}={fv}", m))
    for col in schema.categorical:
        if col in df.columns and col != tc:
            s = _txt(df[col])
            for cv, cnt in s.value_counts().items():
                if int(cast(Any, cnt)) >= min_n:
                    items.append((col, f"{col}={cv}", (s == str(cv)).to_numpy(dtype=bool)))
    for col in schema.numeric_columns:
        if col in df.columns and col != tc:
            v = to_numeric_series(as_series(df, col))
            valid = v.dropna()
            if int(valid.nunique()) < 3:
                continue
            ql, qh = float(valid.quantile(0.25)), float(valid.quantile(0.75))
            if int((lm := (v <= ql).to_numpy(dtype=bool)).sum()) >= min_n:
                items.append((col, f"{col}<=Q25", lm))
            if qh > ql and int((hm := (v >= qh).to_numpy(dtype=bool)).sum()) >= min_n:
                items.append((col, f"{col}>=Q75", hm))
    return items


def _replicate_combos(
    cands: Sequence[str],
    combo_indices: dict[str, tuple[int, ...]],
    items: list[tuple[str, str, np.ndarray]],
    y: np.ndarray,
    base: float,
    min_n: int,
    random_state: int,
) -> list[tuple[Any, ...]]:
    nt = len(y)
    sa = np.zeros(nt, dtype=bool)
    sa[np.random.default_rng(random_state).permutation(nt)[: nt // 2]] = True
    sb = ~sa
    ba = float(np.mean(y[sa])) if sa.any() else base
    bb = float(np.mean(y[sb])) if sb.any() else base
    mh = max(5, min_n // 2)
    r_rows: list[tuple[Any, ...]] = []
    for name in cands:
        cm = np.logical_and.reduce([items[idx][2] for idx in combo_indices[name]])
        ma, mb = cm & sa, cm & sb
        na, nb = int(ma.sum()), int(mb.sum())
        ra = float(np.mean(y[ma])) if na > 0 else np.nan
        rb = float(np.mean(y[mb])) if nb > 0 else np.nan
        replicated = bool(na >= mh and nb >= mh and np.isfinite(ra) and np.isfinite(rb) and (ra - ba) * (rb - bb) > 0)
        r_rows.append((name, na, ra, nb, rb, replicated))
    return r_rows


def _collect_combo_rows(
    items: list[tuple[str, str, np.ndarray]],
    y: np.ndarray,
    base: float,
    min_n: int,
    ks: tuple[int, ...],
) -> tuple[list[tuple[Any, ...]], dict[str, tuple[int, ...]]]:
    nt = len(y)
    lifts = [float(np.mean(y[m])) - base for _, _, m in items]
    rows: list[tuple[Any, ...]] = []
    combo_indices: dict[str, tuple[int, ...]] = {}
    surviving_pairs: list[tuple[int, int, np.ndarray]] = []
    n_items = len(items)
    if 2 in ks or 3 in ks:
        for i in range(n_items):
            ci, li, mi = items[i]
            for j in range(i + 1, n_items):
                cj, lj, mj = items[j]
                if ci == cj:
                    continue
                cm = mi & mj
                nm = int(cm.sum())
                if nm < min_n:
                    continue
                surviving_pairs.append((i, j, cm))
                if 2 in ks and nm < nt:
                    rate = float(y[cm].mean())
                    lift = rate - base
                    lbl = f"{li} & {lj}"
                    combo_indices[lbl] = (i, j)
                    rows.append((lbl, 2, nm, rate, lift, lift - lifts[i] - lifts[j]))
    if 3 in ks:
        for i, j, cm_ij in surviving_pairs:
            ci, cj = items[i][0], items[j][0]
            base_lbl = f"{items[i][1]} & {items[j][1]}"
            base_lift = lifts[i] + lifts[j]
            for m in range(j + 1, n_items):
                cm_col, lm, mm = items[m]
                if cm_col == ci or cm_col == cj:
                    continue
                cm3 = cm_ij & mm
                nm = int(cm3.sum())
                if nm < min_n or nm >= nt:
                    continue
                rate = float(y[cm3].mean())
                lift = rate - base
                lbl = f"{base_lbl} & {lm}"
                combo_indices[lbl] = (i, j, m)
                rows.append((lbl, 3, nm, rate, lift, lift - base_lift - lifts[m]))
    for k in ks:
        if k in (2, 3):
            continue
        for idxs in combinations(range(n_items), k):
            if len({items[i][0] for i in idxs}) < k:
                continue
            cm = np.logical_and.reduce([items[i][2] for i in idxs])
            nm = int(cm.sum())
            if nm < min_n or nm >= nt:
                continue
            rate = float(y[cm].mean())
            lift = rate - base
            lbl = " & ".join(items[i][1] for i in idxs)
            combo_indices[lbl] = idxs
            rows.append((lbl, k, nm, rate, lift, lift - sum(lifts[i] for i in idxs)))
    return rows, combo_indices


def _analyze_combinations(
    df: pd.DataFrame,
    schema: DatasetSchema,
    min_n: int,
    random_state: int = 42,
    ks: tuple[int, ...] = (2, 3),
    top_n: int = 15,
) -> CombinationResult:
    c_cols = ["combination", "k", "n", "target_rate", "lift", "synergy"]
    r_cols = ["combination", "n_split_a", "rate_split_a", "n_split_b", "rate_split_b", "replicated"]
    empty = CombinationResult(0, _frame([], c_cols), _frame([], c_cols), _frame([], c_cols), _frame([], r_cols), 0.0)
    target = _target_series(df, schema.target_column)
    if target is None or df.empty:
        return empty
    v_idx = target.notna()
    wdf = cast(pd.DataFrame, df.loc[v_idx]).reset_index(drop=True)
    y = target.loc[v_idx].to_numpy(dtype=float)
    items = _condition_items(wdf, schema, min_n)
    if not items:
        return empty
    base = float(np.mean(y))
    rows, combo_indices = _collect_combo_rows(items, y, base, min_n, ks)
    if not rows:
        return empty
    adf = _frame(rows, c_cols)
    risky = cast(pd.DataFrame, adf[adf["lift"] > 0]).sort_values(["target_rate", "n"], ascending=[False, False]).head(top_n).reset_index(drop=True)
    prot = cast(pd.DataFrame, adf[adf["lift"] < 0]).sort_values(["target_rate", "n"], ascending=[True, False]).head(top_n).reset_index(drop=True)
    syn = adf.sort_values(["synergy", "n"], ascending=[False, False]).head(top_n).reset_index(drop=True)
    cands = list(dict.fromkeys(risky["combination"].tolist() + prot["combination"].tolist()))
    rdf = _frame(_replicate_combos(cands, combo_indices, items, y, base, min_n, random_state), r_cols)
    return CombinationResult(len(adf), risky, prot, syn, rdf, to_float(rdf["replicated"].mean()) if not rdf.empty else 0.0)


def _subgroup_risk_surfaces(
    df: pd.DataFrame,
    driver_x: str,
    driver_y: str,
    target_col: str,
    subgroup_col: str,
    min_n: int,
    n_bins: int = 4,
) -> dict[str, pd.DataFrame]:
    if driver_x == driver_y or any(not is_identified(c) or c not in df.columns for c in (driver_x, driver_y, target_col, subgroup_col)):
        return {}
    w = pd.DataFrame(
        {
            "x": to_numeric_series(as_series(df, driver_x)),
            "y": to_numeric_series(as_series(df, driver_y)),
            "t": to_numeric_series(as_series(df, target_col)),
            "sub": _txt(df[subgroup_col]),
        }
    ).dropna(subset=["x", "y", "t"])
    nx, ny = int(as_series(w, "x").nunique()), int(as_series(w, "y").nunique())
    if len(w) < min_n or nx < 2 or ny < 2:
        return {}
    w["x_bin"] = cast(pd.Series, pd.qcut(w["x"], q=min(n_bins, nx), duplicates="drop")).astype(str)
    w["y_bin"] = cast(pd.Series, pd.qcut(w["y"], q=min(n_bins, ny), duplicates="drop")).astype(str)
    surfaces, cmin = {}, max(3, min_n // 5)
    for grp, gdf in w.groupby("sub", observed=True):
        if len(gdf) < min_n:
            continue
        agg = cast(pd.DataFrame, gdf.groupby(["y_bin", "x_bin"], observed=True)["t"].agg(count="count", rate="mean").reset_index())
        agg.loc[agg["count"] < cmin, "rate"] = np.nan
        piv = agg.pivot(index="y_bin", columns="x_bin", values="rate")
        if not piv.empty:
            surfaces[str(grp)] = piv
    return surfaces


def _leakage_check(
    df: pd.DataFrame,
    schema: DatasetSchema,
    threshold: float = 0.90,
    target_cramers_v: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    cols = ["feature", "metric", "score", "flagged"]
    tc = schema.target_column
    res = _binary_target(df, tc) if (not df.empty and is_identified(tc) and tc in df.columns) else None
    if res is None:
        return _frame([], cols), ()
    y_num = res[0]
    valid_y = y_num.notna()
    if int(valid_y.sum()) < 20 or int(y_num.loc[valid_y].nunique()) < 2:
        return _frame([], cols), ()
    pre_v = (
        dict(zip(target_cramers_v["feature"].astype(str), target_cramers_v["cramers_v"]))
        if target_cramers_v is not None and not target_cramers_v.empty
        else {}
    )
    all_valid_y = bool(valid_y.all())
    rows: list[dict[str, object]] = []
    flagged: list[str] = []
    for col in df.columns:
        if col == tc:
            continue
        s = as_series(df, str(col))
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            vals = to_numeric_series(s)
            mask = valid_y & vals.notna()
            metric = "roc_auc"
            if int(mask.sum()) >= 20 and int(vals.loc[mask].nunique()) >= 2 and int(y_num.loc[mask].astype(int).nunique()) >= 2:
                auc = float(cast(Any, roc_auc_score(y_num.loc[mask].astype(int), vals.loc[mask])))
                score = max(auc, 1.0 - auc)
            else:
                score = 0.5
        else:
            metric = "cramers_v"
            mask = valid_y & s.notna()
            if all_valid_y and not bool(s.isna().any()) and str(col) in pre_v:
                score = float(pre_v[str(col)])
            elif int(mask.sum()) >= 20:
                score = float(_cramers_pair(as_series(df, str(col)).loc[mask], y_num.loc[mask])[0])
            else:
                score = 0.0
        is_flagged = float(score) >= float(threshold)
        if is_flagged:
            flagged.append(str(col))
        rows.append({"feature": str(col), "metric": metric, "score": round(float(score), 4), "flagged": is_flagged})
    out = _frame(rows, cols)
    if not out.empty:
        out = out.sort_values("score", ascending=False).reset_index(drop=True)
    return out, tuple(flagged)


def _synthetic_notes(
    qa: QualityAuditResult,
    shape: pd.DataFrame,
    flagged: tuple[str, ...],
    combos: CombinationResult,
) -> tuple[str, ...]:
    notes: list[str] = []
    if qa.duplicate_count == 0:
        notes.append("Zero exact duplicate rows detected.")
    if not shape.empty and "outlier_pct" in shape.columns:
        max_out = float(cast(Any, to_numeric_series(as_series(shape, "outlier_pct"))).max())
        if np.isfinite(max_out) and max_out < 1.0:
            notes.append(f"Low numeric outlier rate (max {max_out:.2f}%), consistent with clean/synthetic bounds.")
    if flagged:
        notes.append(f"Leakage check flagged {len(flagged)} column(s): {', '.join(flagged)}.")
    if combos.total_combos > 0 and combos.replication_rate >= 0.8:
        notes.append(f"High split-half combination replication ({combos.replication_rate:.1%}).")
    return tuple(notes)


def run_full_analysis(
    clean_df: pd.DataFrame,
    schema: DatasetSchema,
    raw_text_df: pd.DataFrame | None = None,
    min_n: int | None = None,
    leak_threshold: float = 0.90,
    n_splits: int = 5,
    random_state: int = 42,
    on_step: Callable[[str], None] | None = None,
) -> AnalysisBundle:
    if not isinstance(clean_df, pd.DataFrame):
        raise AnalysisError("clean_df must be a valid pandas DataFrame.")

    def _tick(label: str) -> None:
        if on_step is not None:
            on_step(label)

    r_cnt, c_cnt = len(clean_df), len(clean_df.columns)
    mn = min_n if min_n is not None else compute_min_subgroup_size(r_cnt)
    rs = (
        schema
        if (is_identified(schema.primary_driver) and is_identified(schema.secondary_driver))
        else resolve_drivers(clean_df, schema)
    )
    tc, ts = rs.target_column, _target_series(clean_df, rs.target_column)
    _tick("Auditing data quality...")
    qa = audit_data_quality(clean_df, raw_text_df=raw_text_df)
    nc = [c for c in rs.numeric_columns if c in clean_df.columns]
    cc = [c for c in rs.categorical if c in clean_df.columns]
    bc = [c for c in rs.binary_columns if c in clean_df.columns]
    cbc = cc + bc
    _tick("Computing numeric shape metrics...")
    shape = compute_numeric_shape_metrics(clean_df, nc)
    _tick("Computing Spearman correlations...")
    sp_mat, ranked_sp = _spearman_matrix_and_ranked(
        clean_df, list(dict.fromkeys(nc + bc + ([tc] if is_identified(tc) else []))), tc
    )
    _tick("Analyzing feature combinations...")
    combos = _analyze_combinations(clean_df, rs, mn, random_state=random_state)
    dx, dy = _driver_pair(rs, df=clean_df)
    sub_col = rs.primary_subgroup if is_identified(rs.primary_subgroup) else (cc[0] if cc else UNIDENTIFIED)
    _tick("Computing Cramer's V associations...")
    tv, pv = _cramers_v_tables(clean_df, cbc, tc)
    _tick("Running leakage check...")
    leak_df, flagged = _leakage_check(clean_df, rs, threshold=leak_threshold, target_cramers_v=tv)
    num_desc = cast(pd.DataFrame, pd.DataFrame({c: to_numeric_series(as_series(clean_df, c)) for c in nc}).describe().T) if nc else pd.DataFrame()
    _tick("Computing group target rates...")
    cat_counts = _categorical_summaries(clean_df, cbc)
    group_rates = _target_rates_by_group(clean_df, cbc, tc)
    _tick("Running Mann-Whitney U tests...")
    mw = _mann_whitney_tests(clean_df, nc + bc, tc)
    deciles = _decile_target_curves(clean_df, nc, tc)
    _tick("Computing subgroup risk surfaces...")
    surfaces = _subgroup_risk_surfaces(clean_df, dx, dy, tc, sub_col, mn)
    _tick("Running Kruskal-Wallis tests...")
    kw = _kruskal_wallis_grid(clean_df, nc, cc)
    return AnalysisBundle(
        rs, r_cnt, c_cnt, float(ts.mean()) if ts is not None else None, mn, qa,
        num_desc, shape, cat_counts, group_rates, mw, sp_mat, ranked_sp, deciles,
        combos, surfaces, kw, tv, pv, leak_df, flagged, _synthetic_notes(qa, shape, flagged, combos),
    )
