from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes

from src.common.plotting import (
    PlotArtifact,
    PlotSpec,
    create_grid,
    draw_barh,
    draw_heatmap,
    finish_plot,
    qcut_series,
    run_plot_jobs,
    skip_plot,
)
from src.common.schema import DatasetSchema, is_identified
from src.common.validation import as_series, to_numeric_series
from src.data.analysis import (
    AnalysisBundle,
    CombinationResult,
    build_rate_pivot,
    resolve_driver_pair,
)


def _finish(fig: Any, spec: PlotSpec, assets_dir: Path, suptitle: bool = False) -> PlotArtifact:
    if suptitle:
        fig.suptitle(spec.title)
    return finish_plot(spec, fig, assets_dir)


def _baseline(ax: Any, value: float | None, vertical: bool = False, label: str = "Baseline") -> None:
    if value is None:
        return
    if vertical:
        ax.axvline(value, color="#e53e3e", linestyle="--", linewidth=1.2, label=label)
    else:
        ax.axhline(value, color="#475569", linestyle="--", linewidth=1.2, label=label)


def _barh(
    ax: Any,
    labels: Any,
    values: Any,
    color: Any,
    title: str,
    xlabel: str,
    baseline: float | None = None,
) -> None:
    draw_barh(ax, [str(x) for x in labels], [float(x) for x in values], title, xlabel, color=color)
    if baseline is not None:
        _baseline(ax, baseline, vertical=True)


def _heatmap(
    ax: Any,
    data: pd.DataFrame,
    title: str,
    cmap: str = "coolwarm",
    vmin: float | None = None,
    vmax: float | None = None,
    fmt: str = ".2f",
    annot: bool = True,
    xlabel: str = "",
    ylabel: str = "",
) -> None:
    draw_heatmap(
        ax, data.to_numpy(dtype=float), [str(c) for c in data.columns], [str(i) for i in data.index],
        title, cmap=cmap, vmin=vmin, vmax=vmax, annot=annot, fmt=fmt,
    )
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def _cat(df: pd.DataFrame, col: str) -> pd.Series:
    return as_series(df, col).astype("string").fillna("Missing")


def plot_target_distribution(spec: PlotSpec, df: pd.DataFrame, schema: DatasetSchema, assets_dir: Path) -> PlotArtifact:
    target_col = schema.target_column
    if df.empty or not is_identified(target_col, df):
        return skip_plot(spec, "Target column unavailable.")
    if (series := as_series(df, target_col).dropna()).empty:
        return skip_plot(spec, "Target column has no valid values.")
    counts = series.value_counts().sort_index()
    values = np.asarray(counts.to_numpy(), dtype=float)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar([str(k) for k in counts.index], values, color="#2b6cb0")
    total = float(values.sum())
    for bar, cnt in zip(bars, values):
        pct = (cnt / total * 100.0) if total > 0 else 0.0
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), f"{int(cnt)} ({pct:.1f}%)", ha="center", va="bottom", fontsize=9)
    ax.set_title(f"{spec.title}: {target_col}")
    ax.set_xlabel(target_col)
    ax.set_ylabel("Count")
    return _finish(fig, spec, assets_dir)


def plot_numeric_distributions(spec: PlotSpec, df: pd.DataFrame, schema: DatasetSchema, assets_dir: Path) -> PlotArtifact:
    cols = [c for c in schema.numeric_columns if c in df.columns]
    if df.empty or not cols:
        return skip_plot(spec, "No numeric columns available.")
    fig, axes = create_grid(len(cols))
    for ax, col in zip(axes, cols):
        vals = to_numeric_series(as_series(df, col)).dropna()
        if vals.empty:
            ax.set_title(f"{col} (empty)")
            continue
        sns.histplot(cast(Any, vals), kde=int(vals.nunique()) > 5, ax=ax, color="#3182ce")
        ax.set_title(col)
        ax.set_xlabel(col)
    return _finish(fig, spec, assets_dir, suptitle=True)


def plot_categorical_counts(spec: PlotSpec, df: pd.DataFrame, schema: DatasetSchema, assets_dir: Path) -> PlotArtifact:
    cols = [c for c in schema.categorical if c in df.columns]
    if df.empty or not cols:
        return skip_plot(spec, "No categorical columns available.")
    fig, axes = create_grid(len(cols), max_cols=2)
    for ax, col in zip(axes, cols):
        counts = _cat(df, col).value_counts().head(15)
        _barh(ax, list(counts.index)[::-1], counts.to_numpy()[::-1], "#2f855a", col, "Count")
    return _finish(fig, spec, assets_dir, suptitle=True)


def plot_binary_flag_counts(spec: PlotSpec, df: pd.DataFrame, schema: DatasetSchema, assets_dir: Path) -> PlotArtifact:
    cols = [c for c in schema.binary_columns if c in df.columns and c != schema.target_column]
    if df.empty or not cols:
        return skip_plot(spec, "No binary flag columns available.")
    rates = sorted(
        (
            (c, float((s == 1).mean() * 100.0) if not s.empty else 0.0)
            for c in cols
            for s in (to_numeric_series(as_series(df, c)).dropna(),)
        ),
        key=lambda item: item[1],
    )
    fig, ax = plt.subplots(figsize=(7, max(3.5, 0.45 * len(rates) + 1.5)))
    _barh(ax, [r[0] for r in rates], [r[1] for r in rates], "#805ad5", spec.title, "Prevalence (%)")
    return _finish(fig, spec, assets_dir)


def plot_risk_rate_by_category(
    spec: PlotSpec, df: pd.DataFrame, schema: DatasetSchema, base_rate: float | None, assets_dir: Path
) -> PlotArtifact:
    target_col = schema.target_column
    cols = [c for c in list(schema.categorical) + list(schema.binary_columns) if c in df.columns and c != target_col]
    if df.empty or not is_identified(target_col, df) or not cols:
        return skip_plot(spec, "Target or categorical columns missing.")
    target = to_numeric_series(as_series(df, target_col))
    if target.dropna().empty:
        return skip_plot(spec, "Target has no numeric values.")
    fig, axes = create_grid(len(cols), max_cols=2)
    for ax, col in zip(axes, cols):
        temp = pd.DataFrame({"cat": _cat(df, col), "target": target}).dropna(subset=["target"])
        grouped = cast(pd.Series, temp.groupby("cat", observed=True)["target"].mean()).sort_values(ascending=True).tail(15)
        _barh(ax, [str(k) for k in grouped.index], grouped.to_numpy(), "#dd6b20", f"{target_col} Rate by {col}", "Target Rate", base_rate)
    return _finish(fig, spec, assets_dir, suptitle=True)


def plot_numeric_by_target(spec: PlotSpec, df: pd.DataFrame, schema: DatasetSchema, assets_dir: Path) -> PlotArtifact:
    target_col = schema.target_column
    cols = [c for c in schema.numeric_columns if c in df.columns and c != target_col]
    if df.empty or not is_identified(target_col, df) or not cols:
        return skip_plot(spec, "Target or numeric columns missing.")
    fig, axes = create_grid(len(cols))
    for ax, col in zip(axes, cols):
        sub = pd.DataFrame({col: to_numeric_series(as_series(df, col)), target_col: df[target_col]}).dropna()
        if sub.empty or int(as_series(sub, target_col).nunique()) < 2:
            ax.set_title(f"{col} (insufficient groups)")
            continue
        sns.boxplot(data=sub, x=target_col, y=col, ax=ax, hue=target_col, legend=False)
        ax.set_title(f"{col} by {target_col}")
    return _finish(fig, spec, assets_dir, suptitle=True)


def plot_spearman_correlation(spec: PlotSpec, spearman_matrix: pd.DataFrame, assets_dir: Path) -> PlotArtifact:
    if spearman_matrix.empty or spearman_matrix.shape[0] < 2:
        return skip_plot(spec, "Spearman matrix is empty.")
    size = max(6.0, 0.65 * len(spearman_matrix.columns) + 2.0)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    _heatmap(ax, spearman_matrix, spec.title, "coolwarm", annot=len(spearman_matrix.columns) <= 14, vmin=-1.0, vmax=1.0)
    return _finish(fig, spec, assets_dir)


def plot_decile_risk_curves(
    spec: PlotSpec, decile_curves: dict[str, pd.DataFrame], base_rate: float | None, target_col: str, assets_dir: Path
) -> PlotArtifact:
    if not decile_curves or not is_identified(target_col):
        return skip_plot(spec, "No decile curves available.")
    fig, axes = create_grid(len(decile_curves))
    for ax, col in zip(axes, decile_curves):
        curve = decile_curves[col]
        bins = np.asarray(curve["bin_index"].to_numpy(), dtype=float)
        ax.plot(bins, np.asarray(curve["target_rate"].to_numpy(), dtype=float), marker="o", color="#c53030", linewidth=2)
        _baseline(ax, base_rate, vertical=False)
        ax.set_title(f"{col} -> {target_col}")
        ax.set_xlabel("Quantile Bin")
        ax.set_ylabel("Target Rate")
        ax.set_xticks(bins)
    return _finish(fig, spec, assets_dir, suptitle=True)


def plot_pairwise_risk_heatmaps(
    spec: PlotSpec, df: pd.DataFrame, schema: DatasetSchema, min_n: int, assets_dir: Path
) -> PlotArtifact:
    target_col = schema.target_column
    driver_x, driver_y = resolve_driver_pair(schema, df=df)
    if df.empty or driver_x == driver_y or any(not is_identified(c, df) for c in (target_col, driver_x, driver_y)):
        return skip_plot(spec, "Required driver or target columns missing.")
    sub = pd.DataFrame({
        "x": to_numeric_series(as_series(df, driver_x)),
        "y": to_numeric_series(as_series(df, driver_y)),
        "target": to_numeric_series(as_series(df, target_col)),
    }).dropna()
    if len(sub) < min_n or int(as_series(sub, "x").nunique()) < 2 or int(as_series(sub, "y").nunique()) < 2:
        return skip_plot(spec, "Insufficient data for pairwise heatmap.")
    sub["x_bin"] = qcut_series(as_series(sub, "x")).astype(str)
    sub["y_bin"] = qcut_series(as_series(sub, "y")).astype(str)
    pivot = build_rate_pivot(sub, "x_bin", "y_bin", "target", max(3, min_n // 5))
    if pivot.empty:
        return skip_plot(spec, "Empty pairwise pivot.")
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    _heatmap(ax, pivot, f"{target_col} Rate: {driver_x} vs {driver_y}", "YlOrRd", xlabel=driver_x, ylabel=driver_y)
    return _finish(fig, spec, assets_dir)


def plot_top_combinations(
    spec: PlotSpec, combos: CombinationResult, base_rate: float | None, target_col: str, assets_dir: Path
) -> PlotArtifact:
    if not is_identified(target_col) or (combos.top_risky.empty and combos.top_protective.empty):
        return skip_plot(spec, "No feature combinations available.")
    panels: list[tuple[pd.DataFrame, str, str]] = []
    if not combos.top_risky.empty:
        panels.append((combos.top_risky.head(10).iloc[::-1], "#c53030", f"Top Risky Combinations ({target_col})"))
    if not combos.top_protective.empty:
        panels.append((combos.top_protective.head(10).iloc[::-1], "#2f855a", f"Top Protective Combinations ({target_col})"))
    fig, axes = create_grid(len(panels), max_cols=len(panels))
    for ax, (frame, color, panel_title) in zip(axes, panels):
        _barh(ax, frame["combination"].astype(str), frame["target_rate"].to_numpy(), color, panel_title, "Target Rate", base_rate)
    return _finish(fig, spec, assets_dir)


def _plot_interaction_panel(
    ax: Axes, x_vals: pd.Series, b_vals: pd.Series, y_vals: pd.Series, primary_driver: str, bcol: str, base_rate: float | None
) -> None:
    sub = pd.DataFrame({"x": x_vals, "b": b_vals, "y": y_vals}).dropna()
    if len(sub) < 10 or int(as_series(sub, "x").nunique()) < 2 or int(as_series(sub, "b").nunique()) < 2:
        ax.set_title(f"{primary_driver} x {bcol} (insufficient)")
        return
    sub["x_bin"] = qcut_series(as_series(sub, "x"))
    grouped = cast(pd.Series, sub.groupby(["x_bin", "b"], observed=True)["y"].mean()).reset_index()
    grouped["bin_str"] = grouped["x_bin"].astype(str)
    for flag_val, grp in grouped.groupby("b", observed=True):
        ax.plot(grp["bin_str"].astype(str).tolist(), np.asarray(grp["y"].to_numpy(), dtype=float), marker="o", label=f"{bcol}={int(cast(Any, flag_val))}")
    _baseline(ax, base_rate, vertical=False)
    ax.set_title(f"{primary_driver} x {bcol}")
    ax.set_ylabel("Target Rate")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(fontsize=8)


def plot_continuous_binary_interactions(
    spec: PlotSpec, df: pd.DataFrame, schema: DatasetSchema, base_rate: float | None, assets_dir: Path
) -> PlotArtifact:
    target_col = schema.target_column
    primary_driver, _ = resolve_driver_pair(schema, df=df)
    bin_cols = [c for c in schema.binary_columns if c in df.columns and c != target_col]
    if df.empty or not is_identified(target_col, df) or not is_identified(primary_driver, df) or not bin_cols:
        return skip_plot(spec, "Required continuous or binary columns missing.")
    show_cols = bin_cols[:4]
    fig, axes = create_grid(len(show_cols), max_cols=2)
    x_vals, y_vals = to_numeric_series(as_series(df, primary_driver)), to_numeric_series(as_series(df, target_col))
    for ax, bcol in zip(axes, show_cols):
        _plot_interaction_panel(ax, x_vals, to_numeric_series(as_series(df, bcol)), y_vals, primary_driver, bcol, base_rate)
    return _finish(fig, spec, assets_dir, suptitle=True)


def plot_subgroup_risk_surfaces(
    spec: PlotSpec, surfaces: dict[str, pd.DataFrame], schema: DatasetSchema, assets_dir: Path
) -> PlotArtifact:
    if not surfaces:
        return skip_plot(spec, "No subgroup surfaces available.")
    keys = list(surfaces.keys())[:6]
    fig, axes = create_grid(len(keys), max_cols=3)
    driver_x, driver_y = resolve_driver_pair(schema)
    for ax, key in zip(axes, keys):
        _heatmap(ax, surfaces[key], f"Subgroup: {key}", "YlOrRd", xlabel=driver_x, ylabel=driver_y)
    return _finish(fig, spec, assets_dir, suptitle=True)


def plot_kruskal_wallis_boxplots(spec: PlotSpec, df: pd.DataFrame, kruskal_df: pd.DataFrame, assets_dir: Path) -> PlotArtifact:
    if df.empty or kruskal_df.empty:
        return skip_plot(spec, "No Kruskal-Wallis results available.")
    top_rows = kruskal_df.head(6)
    fig, axes = create_grid(len(top_rows), max_cols=2)
    for ax, row in zip(axes, top_rows.itertuples(index=False)):
        r = cast(Any, row)
        num_col, cat_col = str(r.numeric_col), str(r.categorical_col)
        if num_col not in df.columns or cat_col not in df.columns:
            continue
        sub = pd.DataFrame({num_col: to_numeric_series(as_series(df, num_col)), cat_col: _cat(df, cat_col)}).dropna(subset=[num_col])
        sns.boxplot(data=sub, x=cat_col, y=num_col, ax=ax)
        ax.set_title(f"{num_col} by {cat_col} (eps2={float(r.epsilon_sq):.2f})")
        ax.tick_params(axis="x", rotation=25)
    return _finish(fig, spec, assets_dir, suptitle=True)


def plot_cramers_v_associations(
    spec: PlotSpec, target_v: pd.DataFrame, pair_v: pd.DataFrame, target_col: str, assets_dir: Path
) -> PlotArtifact:
    has_target = not target_v.empty and is_identified(target_col)
    has_pair = not pair_v.empty and pair_v.shape[0] >= 2
    if not has_target and not has_pair:
        return skip_plot(spec, "No Cramers V tables available.")
    fig, axes = create_grid(int(has_target) + int(has_pair), max_cols=int(has_target) + int(has_pair))
    idx = 0
    if has_target:
        ordered = target_v.sort_values("cramers_v", ascending=True)
        _barh(axes[idx], ordered["feature"].astype(str), ordered["cramers_v"].to_numpy(), "#2b6cb0", f"Cramers V vs {target_col}", "Cramers V")
        idx += 1
    if has_pair:
        _heatmap(axes[idx], pair_v, "Pairwise Cramers V", "Blues", annot=pair_v.shape[0] <= 12, vmin=0.0, vmax=1.0)
    return _finish(fig, spec, assets_dir)


def generate_all_plots(
    clean_df: pd.DataFrame,
    analysis: AnalysisBundle,
    assets_dir: Path,
    on_plot: Callable[[str], None] | None = None,
) -> list[PlotArtifact]:
    s, b = analysis.schema, analysis.base_rate
    specs: list[tuple[PlotSpec, Callable[[PlotSpec], PlotArtifact]]] = [
        (PlotSpec("target_distribution", "target_distribution.png", "Target Distribution", "Target Overview"), lambda sp: plot_target_distribution(sp, clean_df, s, assets_dir)),
        (PlotSpec("numeric_distributions", "numeric_distributions.png", "Numeric Feature Distributions", "Univariate Distributions"), lambda sp: plot_numeric_distributions(sp, clean_df, s, assets_dir)),
        (PlotSpec("categorical_counts", "categorical_counts.png", "Categorical Feature Counts", "Univariate Distributions"), lambda sp: plot_categorical_counts(sp, clean_df, s, assets_dir)),
        (PlotSpec("binary_flag_counts", "binary_flag_counts.png", "Binary Signal Prevalence", "Univariate Distributions"), lambda sp: plot_binary_flag_counts(sp, clean_df, s, assets_dir)),
        (PlotSpec("risk_rate_by_category", "risk_rate_by_category.png", "Target Rate by Category", "Bivariate Relationships"), lambda sp: plot_risk_rate_by_category(sp, clean_df, s, b, assets_dir)),
        (PlotSpec("numeric_by_target", "numeric_by_target.png", "Numeric Features by Target", "Bivariate Relationships"), lambda sp: plot_numeric_by_target(sp, clean_df, s, assets_dir)),
        (PlotSpec("spearman_correlation", "spearman_correlation.png", "Spearman Correlation Matrix", "Correlation Structure"), lambda sp: plot_spearman_correlation(sp, analysis.spearman_matrix, assets_dir)),
        (PlotSpec("decile_risk_curves", "decile_risk_curves.png", "Quantile Target Rate Curves", "Non-Linear Risk Curves"), lambda sp: plot_decile_risk_curves(sp, analysis.decile_curves, b, s.target_column, assets_dir)),
        (PlotSpec("pairwise_risk_heatmaps", "pairwise_risk_heatmaps.png", "Pairwise Driver Risk Heatmap", "Interaction Analysis"), lambda sp: plot_pairwise_risk_heatmaps(sp, clean_df, s, analysis.min_n, assets_dir)),
        (PlotSpec("top_combinations", "top_combinations.png", "Top Risky & Protective Combinations", "Combination Analysis"), lambda sp: plot_top_combinations(sp, analysis.combinations, b, s.target_column, assets_dir)),
        (PlotSpec("continuous_binary_interactions", "continuous_binary_interactions.png", "Continuous x Binary Interactions", "Interaction Analysis"), lambda sp: plot_continuous_binary_interactions(sp, clean_df, s, b, assets_dir)),
        (PlotSpec("subgroup_risk_surfaces", "subgroup_risk_surfaces.png", "Subgroup Risk Surfaces", "Subgroup Analysis"), lambda sp: plot_subgroup_risk_surfaces(sp, analysis.subgroup_surfaces, s, assets_dir)),
        (PlotSpec("kruskal_wallis_boxplots", "kruskal_wallis_boxplots.png", "Top Kruskal-Wallis Group Differences", "Group Comparisons"), lambda sp: plot_kruskal_wallis_boxplots(sp, clean_df, analysis.kruskal_wallis, assets_dir)),
        (PlotSpec("cramers_v_associations", "cramers_v_associations.png", "Cramers V Associations", "Association Strength"), lambda sp: plot_cramers_v_associations(sp, analysis.target_cramers_v, analysis.pairwise_cramers_v, s.target_column, assets_dir)),
    ]
    return run_plot_jobs([(sp, lambda fn=fn, sp=sp: fn(sp)) for sp, fn in specs], on_plot)
