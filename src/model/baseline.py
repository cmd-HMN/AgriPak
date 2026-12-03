from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common.errors import InputNotFoundError, TransformError
from src.common.io import load_dataset
from src.common.schema import (
    DatasetSchema,
    extract_binary_target,
    infer_schema,
    series_to_text,
)
from src.common.validation import as_series, require_non_empty, to_numeric_series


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
class BaselineMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    train_rows: int
    test_rows: int
    n_features: int
    target_column: str
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]


def load_split_folder(splits_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = Path(splits_dir)
    train_path = base / "train.csv"
    test_path = base / "test.csv"
    if not train_path.is_file():
        raise InputNotFoundError(f"Training split file not found: '{train_path}'")
    if not test_path.is_file():
        raise InputNotFoundError(f"Test split file not found: '{test_path}'")
    return load_dataset(train_path), load_dataset(test_path)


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


def build_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        num_steps: list[tuple[str, Any]] = [
            ("impute", SimpleImputer(strategy="median"))
        ]
        if scale_numeric:
            num_steps.append(("scale", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), num_cols))
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="most_frequent")),
                (
                    "encode",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))
    if not transformers:
        raise TransformError("No usable numeric or categorical features found.")
    return ColumnTransformer(transformers=transformers, remainder="drop")


def train_evaluate_logistic(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_column: str | None = None,
    random_state: int = 42,
) -> BaselineMetrics:
    splits = prepare_splits(train_df, test_df, target_column=target_column)
    pipe = Pipeline(
        [
            (
                "prep",
                build_preprocessor(
                    list(splits.num_cols), list(splits.cat_cols), scale_numeric=True
                ),
            ),
            (
                "clf",
                LogisticRegression(max_iter=1000, random_state=int(random_state)),
            ),
        ]
    )
    pipe.fit(splits.x_train, splits.y_train)
    y_pred = np.asarray(pipe.predict(splits.x_test), dtype=int)
    y_prob = np.asarray(pipe.predict_proba(splits.x_test), dtype=float)[:, 1]
    cm = confusion_matrix(splits.y_test, y_pred, labels=[0, 1])
    return BaselineMetrics(
        accuracy=round(float(accuracy_score(splits.y_test, y_pred)), 4),
        precision=round(
            float(precision_score(splits.y_test, y_pred, zero_division=cast(Any, 0))), 4
        ),
        recall=round(
            float(recall_score(splits.y_test, y_pred, zero_division=cast(Any, 0))), 4
        ),
        f1=round(float(f1_score(splits.y_test, y_pred, zero_division=cast(Any, 0))), 4),
        roc_auc=round(float(roc_auc_score(splits.y_test, y_prob)), 4),
        train_rows=len(train_df),
        test_rows=len(test_df),
        n_features=len(splits.num_cols) + len(splits.cat_cols),
        target_column=splits.target_column,
        confusion_matrix=(
            (int(cm[0, 0]), int(cm[0, 1])),
            (int(cm[1, 0]), int(cm[1, 1])),
        ),
    )


def run_baseline(
    splits_dir: Path,
    target_column: str | None = None,
    random_state: int = 42,
) -> BaselineMetrics:
    train_df, test_df = load_split_folder(splits_dir)
    return train_evaluate_logistic(
        train_df, test_df, target_column=target_column, random_state=random_state
    )
