from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.common.errors import InvalidArgumentError, TransformError
from src.common.io import ensure_directory, save_dataframe, write_text_file
from src.common.validation import to_float
from src.model.baseline import (
    PreparedSplits,
    build_preprocessor,
    prepare_splits,
    score_binary_estimator,
)

DEFAULT_CV_TEST_GAP_THRESHOLD = 0.01
DEFAULT_OVERFIT_GAP_THRESHOLD = 0.03
_METRICS = ("accuracy", "precision", "recall", "f1")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    scale_numeric: bool
    estimator: Any


@dataclass(frozen=True)
class ComparisonBundle:
    comparison_df: pd.DataFrame
    selected_model: str
    selected_confusion_matrix: tuple[tuple[int, int], tuple[int, int]]
    target_column: str
    train_rows: int
    test_rows: int
    train_positive_rate: float
    test_positive_rate: float
    n_features: int
    n_splits: int
    random_state: int
    cv_test_gap_threshold: float
    overfit_gap_threshold: float


def default_model_specs(random_state: int = 42) -> tuple[ModelSpec, ...]:
    seed = int(random_state)
    return (
        ModelSpec(
            "Logistic Regression",
            True,
            LogisticRegression(max_iter=1000, random_state=seed),
        ),
        ModelSpec("Decision Tree", False, DecisionTreeClassifier(random_state=seed)),
        ModelSpec(
            "Random Forest",
            False,
            RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
        ),
        ModelSpec(
            "Gradient Boosting", False, GradientBoostingClassifier(random_state=seed)
        ),
        ModelSpec("Linear SVM", True, LinearSVC(random_state=seed)),
        ModelSpec(
            "KNN (k=15)", True, KNeighborsClassifier(n_neighbors=15, n_jobs=-1)
        ),
    )


def _pretransform_splits(
    splits: PreparedSplits,
    cv: StratifiedKFold,
    scale_flags: set[bool],
) -> tuple[
    dict[bool, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
    dict[bool, tuple[np.ndarray, np.ndarray]],
    np.ndarray,
    np.ndarray,
]:
    y_train_np = splits.y_train.to_numpy(dtype=int)
    y_test_np = splits.y_test.to_numpy(dtype=int)
    fold_indices = list(cv.split(splits.x_train, y_train_np))
    num_cols, cat_cols = list(splits.num_cols), list(splits.cat_cols)
    fold_cache: dict[
        bool, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    ] = {}
    full_cache: dict[bool, tuple[np.ndarray, np.ndarray]] = {}
    for scale in scale_flags:
        folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for tr_i, va_i in fold_indices:
            prep = build_preprocessor(num_cols, cat_cols, scale_numeric=scale)
            x_tr = np.ascontiguousarray(
                prep.fit_transform(splits.x_train.iloc[tr_i]), dtype=float
            )
            x_va = np.ascontiguousarray(
                prep.transform(splits.x_train.iloc[va_i]), dtype=float
            )
            folds.append((x_tr, y_train_np[tr_i], x_va, y_train_np[va_i]))
        fold_cache[scale] = folds
        prep_full = build_preprocessor(num_cols, cat_cols, scale_numeric=scale)
        full_cache[scale] = (
            np.ascontiguousarray(prep_full.fit_transform(splits.x_train), dtype=float),
            np.ascontiguousarray(prep_full.transform(splits.x_test), dtype=float),
        )
    return fold_cache, full_cache, y_train_np, y_test_np


def _eval_fold(
    estimator: Any,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
) -> tuple[float, float, float, float, float]:
    est = cast(Any, clone(estimator))
    est.fit(x_tr, y_tr)
    p_va = np.asarray(est.predict(x_va), dtype=int)
    p_tr = np.asarray(est.predict(x_tr), dtype=int)
    zd = cast(Any, 0)
    return (
        float(accuracy_score(y_va, p_va)),
        float(precision_score(y_va, p_va, zero_division=zd)),
        float(recall_score(y_va, p_va, zero_division=zd)),
        float(f1_score(y_va, p_va, zero_division=zd)),
        float(f1_score(y_tr, p_tr, zero_division=zd)),
    )


def _evaluate_single_model(
    spec: ModelSpec,
    folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    full_xy: tuple[np.ndarray, np.ndarray],
    y_train_np: np.ndarray,
    y_test_np: np.ndarray,
) -> tuple[dict[str, object], tuple[tuple[int, int], tuple[int, int]]]:
    t0 = time.perf_counter()
    if len(y_train_np) < 2000 or getattr(spec.estimator, "n_jobs", None) == -1:
        fold_res = [_eval_fold(spec.estimator, *fd) for fd in folds]
    else:
        n_jobs = min(len(folds), os.cpu_count() or 1)
        prefer = "threads" if spec.name != "Gradient Boosting" else "processes"
        fold_res = Parallel(n_jobs=n_jobs, prefer=prefer)(
            delayed(_eval_fold)(spec.estimator, *fd) for fd in folds
        )
    elapsed = time.perf_counter() - t0
    arr = np.asarray(fold_res, dtype=float)
    x_tr_full, x_te_full = full_xy
    est = cast(Any, clone(spec.estimator))
    est.fit(x_tr_full, y_train_np)
    test_metrics, _, cm_tuple = score_binary_estimator(est, x_te_full, y_test_np)
    row: dict[str, object] = {"model": spec.name}
    for idx, metric in enumerate(_METRICS):
        vals = arr[:, idx]
        row[f"cv_{metric}_mean"] = float(np.mean(vals))
        row[f"cv_{metric}_std"] = float(np.std(vals, ddof=1))
    row["train_f1_mean"] = float(np.mean(arr[:, 4]))
    row["cv_seconds"] = round(elapsed, 2)
    for metric in _METRICS:
        row[f"test_{metric}"] = test_metrics[metric]
    row["test_roc_auc"] = test_metrics["roc_auc"]
    return row, cm_tuple


def _add_gap_and_flag_columns(
    df: pd.DataFrame,
    cv_test_gap_threshold: float,
    overfit_gap_threshold: float,
) -> pd.DataFrame:
    gap_cols = []
    for metric in _METRICS:
        col = f"{metric}_gap_cv_minus_test"
        df[col] = df[f"cv_{metric}_mean"] - df[f"test_{metric}"]
        gap_cols.append(col)
    df["max_abs_cv_test_gap"] = df[gap_cols].abs().max(axis=1)
    df["train_minus_cv_f1"] = df["train_f1_mean"] - df["cv_f1_mean"]
    df["cv_test_flag"] = np.where(
        df["max_abs_cv_test_gap"] >= cv_test_gap_threshold, "FLAG", "OK"
    )
    df["overfit_flag"] = np.where(
        df["train_minus_cv_f1"] >= overfit_gap_threshold, "OVERFIT", "OK"
    )
    return df.sort_values("cv_f1_mean", ascending=False).reset_index(drop=True)


def run_model_comparison(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_column: str | None = None,
    n_splits: int = 5,
    random_state: int = 42,
    cv_test_gap_threshold: float = DEFAULT_CV_TEST_GAP_THRESHOLD,
    overfit_gap_threshold: float = DEFAULT_OVERFIT_GAP_THRESHOLD,
    specs: tuple[ModelSpec, ...] | None = None,
    on_model: Callable[[str], None] | None = None,
) -> ComparisonBundle:
    if n_splits < 2:
        raise InvalidArgumentError(f"n_splits must be >= 2, got {n_splits}.")
    splits = prepare_splits(train_df, test_df, target_column=target_column)
    min_class = int(splits.y_train.value_counts().min())
    if min_class < n_splits:
        raise TransformError(
            f"Minimum training class count ({min_class}) is less than n_splits ({n_splits})."
        )
    active_specs = specs if specs is not None else default_model_specs(random_state)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_cache, full_cache, y_train_np, y_test_np = _pretransform_splits(
        splits, cv, {s.scale_numeric for s in active_specs}
    )
    rows: list[dict[str, object]] = []
    cms: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {}
    for spec in active_specs:
        if on_model is not None:
            on_model(spec.name)
        row, cm = _evaluate_single_model(
            spec,
            fold_cache[spec.scale_numeric],
            full_cache[spec.scale_numeric],
            y_train_np,
            y_test_np,
        )
        rows.append(row)
        cms[spec.name] = cm
    table = _add_gap_and_flag_columns(
        pd.DataFrame(rows), cv_test_gap_threshold, overfit_gap_threshold
    )
    selected_model = str(table.iloc[0]["model"])
    return ComparisonBundle(
        comparison_df=table,
        selected_model=selected_model,
        selected_confusion_matrix=cms[selected_model],
        target_column=splits.target_column,
        train_rows=len(train_df),
        test_rows=len(test_df),
        train_positive_rate=float(y_train_np.mean()),
        test_positive_rate=float(y_test_np.mean()),
        n_features=len(splits.num_cols) + len(splits.cat_cols),
        n_splits=n_splits,
        random_state=random_state,
        cv_test_gap_threshold=cv_test_gap_threshold,
        overfit_gap_threshold=overfit_gap_threshold,
    )


def format_comparison_markdown(comparison_df: pd.DataFrame) -> str:
    lines = [
        "| Model | CV Accuracy | CV Precision | CV Recall | CV F1 | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | F1 Gap (CV-Test) | CV-Test Flag | Train-CV F1 Gap | Overfit Flag |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |",
    ]
    for row in comparison_df.itertuples(index=False):
        r = cast(Any, row)
        lines.append(
            f"| {r.model} "
            f"| {to_float(r.cv_accuracy_mean):.4f} ± {to_float(r.cv_accuracy_std):.4f} "
            f"| {to_float(r.cv_precision_mean):.4f} ± {to_float(r.cv_precision_std):.4f} "
            f"| {to_float(r.cv_recall_mean):.4f} ± {to_float(r.cv_recall_std):.4f} "
            f"| {to_float(r.cv_f1_mean):.4f} ± {to_float(r.cv_f1_std):.4f} "
            f"| {to_float(r.test_accuracy):.4f} "
            f"| {to_float(r.test_precision):.4f} "
            f"| {to_float(r.test_recall):.4f} "
            f"| {to_float(r.test_f1):.4f} "
            f"| {to_float(r.test_roc_auc):.4f} "
            f"| {to_float(r.f1_gap_cv_minus_test):+.4f} "
            f"| {r.cv_test_flag} "
            f"| {to_float(r.train_minus_cv_f1):+.4f} "
            f"| {r.overfit_flag} |"
        )
    return "\n".join(lines) + "\n"


def save_comparison_results(
    bundle: ComparisonBundle,
    output_dir: Path,
) -> tuple[Path, Path]:
    out = ensure_directory(output_dir)
    export_df = bundle.comparison_df.copy()
    num_cols = export_df.select_dtypes(include=[np.number]).columns
    export_df[num_cols] = export_df[num_cols].round(4)
    csv_path = save_dataframe(export_df, out / "model_comparison.csv")
    md_path = write_text_file(
        format_comparison_markdown(bundle.comparison_df),
        out / "model_comparison.md",
    )
    return csv_path, md_path
