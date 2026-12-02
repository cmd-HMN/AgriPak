from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

from src.common.report.plotting import (
    PlotArtifact,
    PlotSpec,
    finish_plot,
    run_plot_jobs,
    skip_plot,
)
from src.model.comparison.evaluate import ComparisonBundle

_SPEC_CV_METRICS = PlotSpec(
    "cv_metrics_comparison",
    "cv_metrics_comparison.png",
    "Stratified 5-Fold CV Performance (Mean ± 1 Std)",
    "Stratified 5-fold cross-validation accuracy, precision, recall, and F1 on the training split",
)
_SPEC_CV_TEST = PlotSpec(
    "cv_vs_test_comparison",
    "cv_vs_test_comparison.png",
    "CV vs Holdout Test Comparison (F1 & Recall)",
    "Side-by-side 5-fold CV mean vs holdout test F1 and recall with delta annotations",
)
_SPEC_CM = PlotSpec(
    "selected_model_confusion_matrix",
    "selected_model_confusion_matrix.png",
    "Holdout Test Confusion Matrix (Selected Model)",
    "Holdout test confusion matrix for the selected AgriPak project model",
)


def _plot_cv_metrics(bundle: ComparisonBundle, out_dir: Path) -> PlotArtifact:
    df = bundle.comparison_df
    if df.empty:
        return skip_plot(_SPEC_CV_METRICS, "No comparison results available")
    metrics = ("accuracy", "precision", "recall", "f1")
    labels = ("Accuracy", "Precision", "Recall", "F1")
    x = np.arange(len(df))
    width = 0.19
    fig, ax = plt.subplots(figsize=(12, 5.2))
    for i, (metric, label) in enumerate(zip(metrics, labels)):
        means = df[f"cv_{metric}_mean"].to_numpy(dtype=float)
        stds = df[f"cv_{metric}_std"].to_numpy(dtype=float)
        offset = (i - 1.5) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=3, label=label, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"].astype(str).tolist(), rotation=15, ha="right")
    min_val = min(
        float(np.min(df[f"cv_{m}_mean"].to_numpy(dtype=float))) for m in metrics
    )
    ax.set_ylim(max(0.0, min(0.75, min_val - 0.05)), 1.0)
    ax.set_ylabel(f"{bundle.n_splits}-Fold CV Score")
    ax.set_title(
        f"Stratified {bundle.n_splits}-Fold CV Performance (Mean ± 1 Std on Training Set)"
    )
    ax.legend(loc="lower right", ncol=4, frameon=True)
    ax.grid(axis="y", alpha=0.3)
    return finish_plot(_SPEC_CV_METRICS, fig, out_dir)


def _plot_cv_vs_test(bundle: ComparisonBundle, out_dir: Path) -> PlotArtifact:
    df = bundle.comparison_df
    if df.empty:
        return skip_plot(_SPEC_CV_TEST, "No comparison results available")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    y_pos = np.arange(len(df))
    bar_h = 0.36
    model_names = df["model"].astype(str).tolist()
    panels = (
        (axes[0], "f1", f"F1 Score: {bundle.n_splits}-Fold CV vs Holdout Test"),
        (
            axes[1],
            "recall",
            f"Recall (Low-Yield Risk): {bundle.n_splits}-Fold CV vs Holdout Test",
        ),
    )
    for ax, metric, title in panels:
        cv_vals = df[f"cv_{metric}_mean"].to_numpy(dtype=float)
        test_vals = df[f"test_{metric}"].to_numpy(dtype=float)
        ax.barh(y_pos - bar_h / 2, cv_vals, height=bar_h, label="CV Mean", alpha=0.9)
        ax.barh(
            y_pos + bar_h / 2, test_vals, height=bar_h, label="Holdout Test", alpha=0.9
        )
        for idx, (cv_v, ts_v) in enumerate(zip(cv_vals, test_vals)):
            ax.text(
                max(cv_v, ts_v) + 0.002,
                idx,
                f"Δ={cv_v - ts_v:+.4f}",
                va="center",
                fontsize=8.5,
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(model_names)
        ax.invert_yaxis()
        low = max(0.0, min(0.75, float(min(cv_vals.min(), test_vals.min())) - 0.05))
        ax.set_xlim(low, min(1.05, float(max(cv_vals.max(), test_vals.max())) + 0.08))
        ax.set_xlabel(metric.upper())
        ax.set_title(title)
        ax.legend(loc="lower right")
        ax.grid(axis="x", alpha=0.3)
    return finish_plot(_SPEC_CV_TEST, fig, out_dir)


def _plot_confusion_matrix(bundle: ComparisonBundle, out_dir: Path) -> PlotArtifact:
    cm = np.asarray(bundle.selected_confusion_matrix, dtype=int)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["normal_yield (0)", "low_yield_risk (1)"],
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"Holdout Test Confusion Matrix — {bundle.selected_model}")
    ax.grid(False)
    return finish_plot(_SPEC_CM, fig, out_dir)


def generate_model_plots(
    bundle: ComparisonBundle,
    out_dir: Path,
    on_plot: Callable[[str], None] | None = None,
) -> list[PlotArtifact]:
    jobs = [
        (_SPEC_CV_METRICS, lambda: _plot_cv_metrics(bundle, out_dir)),
        (_SPEC_CV_TEST, lambda: _plot_cv_vs_test(bundle, out_dir)),
        (_SPEC_CM, lambda: _plot_confusion_matrix(bundle, out_dir)),
    ]
    return run_plot_jobs(jobs, on_plot)
