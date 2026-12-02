from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.common.core.errors import InvalidArgumentError, TransformError
from src.common.core.io import ensure_directory, save_dataframe, write_text_file
from src.common.core.validation import (
    as_series,
    require_non_empty,
    to_float,
    to_numeric_series,
)
from src.common.dataset.columns import (
    DatasetSchema,
    extract_binary_target,
    infer_schema,
    series_to_text,
)
from src.model.baseline.logistic import load_split_folder
from src.model.comparison.registry import (
    ModelSpec,
    build_model_pipelines,
    default_model_specs,
)

DEFAULT_CV_TEST_GAP_THRESHOLD = 0.01
DEFAULT_OVERFIT_GAP_THRESHOLD = 0.03


@dataclass(frozen=True)
class PreparedSplits:
    x_train: pd.DataFrame
    y_train: pd.Series
    x_test: pd.DataFrame
    y_test: pd.Series
    target_column: str
    num_cols: tuple[str, ...]
    cat_cols: tuple[str, ...]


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


def _feature_lists(
    df: pd.DataFrame,
    schema: DatasetSchema,
    target: str,
) -> tuple[list[str], list[str]]:
    num_cols = [
        c
        for c in list(schema.numeric_columns) + list(schema.binary_columns)
        if c in df.columns and c != target
    ]
    cat_cols = [c for c in list(schema.categorical) if c in df.columns and c != target]
    return list(dict.fromkeys(num_cols)), list(dict.fromkeys(cat_cols))


def _prepare_frame(
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
) -> pd.DataFrame:
    cols = [c for c in num_cols + cat_cols if c in df.columns]
    work = df.loc[:, cols].copy()
    for col in num_cols:
        if col in work.columns:
            work[col] = to_numeric_series(as_series(work, col))
    for col in cat_cols:
        if col in work.columns:
            work[col] = series_to_text(as_series(work, col))
    return work


def prepare_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_column: str | None = None,
) -> PreparedSplits:
    require_non_empty(train_df, "train_df")
    require_non_empty(test_df, "test_df")
    schema = infer_schema(train_df, target_column=target_column)
    target = target_column or schema.target_column
    if not target or target not in train_df.columns or target not in test_df.columns:
        raise TransformError(
            "Target column could not be identified in both train and test splits."
        )
    y_train = extract_binary_target(train_df, target)
    y_test = extract_binary_target(test_df, target)
    if (
        bool(y_train.isna().any())
        or bool(y_test.isna().any())
        or y_train.nunique() < 2
        or y_test.nunique() < 2
    ):
        raise TransformError(
            f"Target column '{target}' must contain both classes without NaNs in train and test splits."
        )
    num_cols, cat_cols = _feature_lists(train_df, schema, target)
    common_num = [c for c in num_cols if c in test_df.columns]
    common_cat = [c for c in cat_cols if c in test_df.columns]
    if not common_num and not common_cat:
        raise TransformError("No shared numeric or categorical features across splits.")
    return PreparedSplits(
        x_train=_prepare_frame(train_df, common_num, common_cat),
        y_train=y_train.astype(int),
        x_test=_prepare_frame(test_df, common_num, common_cat),
        y_test=y_test.astype(int),
        target_column=target,
        num_cols=tuple(common_num),
        cat_cols=tuple(common_cat),
    )


def _compute_roc_auc(pipe: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> float:
    if hasattr(pipe, "predict_proba"):
        scores = np.asarray(pipe.predict_proba(x_test), dtype=float)[:, 1]
        return float(roc_auc_score(y_test, scores))
    if hasattr(pipe, "decision_function"):
        scores = np.asarray(pipe.decision_function(x_test), dtype=float)
        return float(roc_auc_score(y_test, scores))
    return float("nan")


def _evaluate_single_model(
    name: str,
    pipe: Pipeline,
    splits: PreparedSplits,
    cv: StratifiedKFold,
) -> tuple[dict[str, object], np.ndarray]:
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }
    t0 = time.perf_counter()
    cv_scores = cross_validate(
        pipe,
        splits.x_train,
        splits.y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1,
    )
    elapsed = time.perf_counter() - t0
    pipe.fit(splits.x_train, splits.y_train)
    y_pred = np.asarray(pipe.predict(splits.x_test), dtype=int)
    row: dict[str, object] = {
        "model": name,
        "cv_accuracy_mean": float(np.mean(cv_scores["test_accuracy"])),
        "cv_accuracy_std": float(np.std(cv_scores["test_accuracy"], ddof=1)),
        "cv_precision_mean": float(np.mean(cv_scores["test_precision"])),
        "cv_precision_std": float(np.std(cv_scores["test_precision"], ddof=1)),
        "cv_recall_mean": float(np.mean(cv_scores["test_recall"])),
        "cv_recall_std": float(np.std(cv_scores["test_recall"], ddof=1)),
        "cv_f1_mean": float(np.mean(cv_scores["test_f1"])),
        "cv_f1_std": float(np.std(cv_scores["test_f1"], ddof=1)),
        "train_f1_mean": float(np.mean(cv_scores["train_f1"])),
        "cv_seconds": round(elapsed, 2),
        "test_accuracy": float(accuracy_score(splits.y_test, y_pred)),
        "test_precision": float(
            precision_score(splits.y_test, y_pred, zero_division=cast(Any, 0))
        ),
        "test_recall": float(
            recall_score(splits.y_test, y_pred, zero_division=cast(Any, 0))
        ),
        "test_f1": float(f1_score(splits.y_test, y_pred, zero_division=cast(Any, 0))),
        "test_roc_auc": _compute_roc_auc(pipe, splits.x_test, splits.y_test),
    }
    return row, y_pred


def _add_gap_and_flag_columns(
    df: pd.DataFrame,
    cv_test_gap_threshold: float,
    overfit_gap_threshold: float,
) -> pd.DataFrame:
    out = df.copy()
    for metric in ("accuracy", "precision", "recall", "f1"):
        out[f"{metric}_gap_cv_minus_test"] = (
            out[f"cv_{metric}_mean"] - out[f"test_{metric}"]
        )
    gap_cols = [
        f"{m}_gap_cv_minus_test" for m in ("accuracy", "precision", "recall", "f1")
    ]
    out["max_abs_cv_test_gap"] = out[gap_cols].abs().max(axis=1)
    out["train_minus_cv_f1"] = out["train_f1_mean"] - out["cv_f1_mean"]
    out["cv_test_flag"] = np.where(
        out["max_abs_cv_test_gap"] >= cv_test_gap_threshold, "FLAG", "OK"
    )
    out["overfit_flag"] = np.where(
        out["train_minus_cv_f1"] >= overfit_gap_threshold, "OVERFIT", "OK"
    )
    return out.sort_values("cv_f1_mean", ascending=False).reset_index(drop=True)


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
    pipelines = build_model_pipelines(
        list(splits.num_cols),
        list(splits.cat_cols),
        random_state=random_state,
        specs=active_specs,
    )
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows: list[dict[str, object]] = []
    preds: dict[str, np.ndarray] = {}
    for name, pipe in pipelines.items():
        if on_model is not None:
            on_model(name)
        row, y_pred = _evaluate_single_model(name, pipe, splits, cv)
        rows.append(row)
        preds[name] = y_pred
    table = _add_gap_and_flag_columns(
        pd.DataFrame(rows), cv_test_gap_threshold, overfit_gap_threshold
    )
    selected_model = str(table.iloc[0]["model"])
    cm = confusion_matrix(splits.y_test, preds[selected_model], labels=[0, 1])
    return ComparisonBundle(
        comparison_df=table,
        selected_model=selected_model,
        selected_confusion_matrix=(
            (int(cm[0, 0]), int(cm[0, 1])),
            (int(cm[1, 0]), int(cm[1, 1])),
        ),
        target_column=splits.target_column,
        train_rows=len(train_df),
        test_rows=len(test_df),
        train_positive_rate=float(splits.y_train.mean()),
        test_positive_rate=float(splits.y_test.mean()),
        n_features=len(splits.num_cols) + len(splits.cat_cols),
        n_splits=n_splits,
        random_state=random_state,
        cv_test_gap_threshold=cv_test_gap_threshold,
        overfit_gap_threshold=overfit_gap_threshold,
    )


def run_comparison_from_dir(
    splits_dir: Path,
    target_column: str | None = None,
    n_splits: int = 5,
    random_state: int = 42,
    specs: tuple[ModelSpec, ...] | None = None,
    on_model: Callable[[str], None] | None = None,
) -> ComparisonBundle:
    train_df, test_df = load_split_folder(splits_dir)
    return run_model_comparison(
        train_df,
        test_df,
        target_column=target_column,
        n_splits=n_splits,
        random_state=random_state,
        specs=specs,
        on_model=on_model,
    )


def format_comparison_markdown(comparison_df: pd.DataFrame) -> str:
    lines = [
        "| Model | CV Accuracy | CV Precision | CV Recall | CV F1 | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | F1 Gap (CV-Test) | CV-Test Flag | Train-CV F1 Gap | Overfit Flag |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |",
    ]
    for _, r in comparison_df.iterrows():
        lines.append(
            f"| {r['model']} "
            f"| {to_float(r['cv_accuracy_mean']):.4f} ± {to_float(r['cv_accuracy_std']):.4f} "
            f"| {to_float(r['cv_precision_mean']):.4f} ± {to_float(r['cv_precision_std']):.4f} "
            f"| {to_float(r['cv_recall_mean']):.4f} ± {to_float(r['cv_recall_std']):.4f} "
            f"| {to_float(r['cv_f1_mean']):.4f} ± {to_float(r['cv_f1_std']):.4f} "
            f"| {to_float(r['test_accuracy']):.4f} "
            f"| {to_float(r['test_precision']):.4f} "
            f"| {to_float(r['test_recall']):.4f} "
            f"| {to_float(r['test_f1']):.4f} "
            f"| {to_float(r['test_roc_auc']):.4f} "
            f"| {to_float(r['f1_gap_cv_minus_test']):+.4f} "
            f"| {r['cv_test_flag']} "
            f"| {to_float(r['train_minus_cv_f1']):+.4f} "
            f"| {r['overfit_flag']} |"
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
