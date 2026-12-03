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
from src.common.schema import extract_binary_target, infer_schema, series_to_text
from src.common.validation import (
    DEFAULT_BINARY_MAP,
    DEFAULT_MISSING_TOKENS,
    as_series,
    require_non_empty,
    to_numeric_series,
)

_NON_CAT_TOKENS = DEFAULT_MISSING_TOKENS | DEFAULT_BINARY_MAP.keys()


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
    train_path, test_path = base / "train.csv", base / "test.csv"
    if not train_path.is_file():
        raise InputNotFoundError(f"Training split file not found: '{train_path}'")
    if not test_path.is_file():
        raise InputNotFoundError(f"Test split file not found: '{test_path}'")
    return load_dataset(train_path), load_dataset(test_path)


def _fast_classify_columns(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target: str,
) -> tuple[list[str], list[str]] | None:
    cont, disc, bins, cats = [], [], [], []
    for col in (str(c) for c in train_df.columns):
        if col == target or col not in test_df.columns:
            continue
        s = as_series(train_df, col)
        if pd.api.types.is_bool_dtype(s.dtype):
            if int(s.nunique(dropna=True)) == 2:
                bins.append(col)
            continue
        if pd.api.types.is_numeric_dtype(s.dtype):
            vals = to_numeric_series(s).dropna()
            nu = int(vals.nunique())
            if nu == 2:
                bins.append(col)
            elif nu > 2:
                is_disc = nu <= 20 and (
                    pd.api.types.is_integer_dtype(s.dtype) or bool((vals % 1 == 0).all())
                )
                (disc if is_disc else cont).append(col)
            continue
        if pd.api.types.is_datetime64_any_dtype(s.dtype):
            continue
        uniq = s.dropna().unique()
        if len(uniq) == 0:
            continue
        if len(uniq) > 80:
            return None
        vals = pd.Series(list(uniq), dtype="string").str.strip()
        if (
            bool((vals == "").any())
            or bool(vals.str.lower().isin(_NON_CAT_TOKENS).any())
            or bool(to_numeric_series(vals).notna().any())
            or (float(vals.str.len().mean()) > 48.0 and len(vals) > 20)
        ):
            return None
        cats.append(col)
    return cont + disc + bins, cats


def _prepare_frame(
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
) -> pd.DataFrame:
    work = df.loc[:, num_cols + cat_cols].copy()
    for col in num_cols:
        s = as_series(work, col)
        if not (pd.api.types.is_numeric_dtype(s.dtype) and not pd.api.types.is_bool_dtype(s.dtype)):
            work[col] = to_numeric_series(s)
    for col in cat_cols:
        work[col] = series_to_text(as_series(work, col))
    return work


def prepare_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_column: str | None = None,
) -> PreparedSplits:
    require_non_empty(train_df, "train_df")
    require_non_empty(test_df, "test_df")
    target = target_column
    fast_cols = (
        _fast_classify_columns(train_df, test_df, target)
        if target and target in train_df.columns and target in test_df.columns
        else None
    )
    if fast_cols is None:
        schema = infer_schema(train_df, target_column=target_column)
        target = target_column or schema.target_column
        if not target or target not in train_df.columns or target not in test_df.columns:
            raise TransformError(
                "Target column could not be identified in both train and test splits."
            )
        common_num = [
            c
            for c in dict.fromkeys(list(schema.numeric_columns) + list(schema.binary_columns))
            if c in test_df.columns and c != target
        ]
        common_cat = [
            c for c in dict.fromkeys(schema.categorical) if c in test_df.columns and c != target
        ]
    else:
        common_num, common_cat = fast_cols
    assert target is not None
    y_train, y_test = extract_binary_target(train_df, target), extract_binary_target(test_df, target)
    if (
        bool(y_train.isna().any())
        or bool(y_test.isna().any())
        or y_train.nunique() < 2
        or y_test.nunique() < 2
    ):
        raise TransformError(
            f"Target column '{target}' must contain both classes without NaNs in train and test splits."
        )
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
        num_steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median"))]
        if scale_numeric:
            num_steps.append(("scale", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), num_cols))
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))
    if not transformers:
        raise TransformError("No usable numeric or categorical features found.")
    return ColumnTransformer(transformers=transformers, remainder="drop")


def score_binary_estimator(
    estimator: Any,
    x_test: Any,
    y_test: Any,
) -> tuple[dict[str, float], np.ndarray, tuple[tuple[int, int], tuple[int, int]]]:
    if hasattr(estimator, "predict_proba"):
        probs = np.asarray(estimator.predict_proba(x_test), dtype=float)
        classes = np.asarray(estimator.classes_, dtype=int)
        y_pred = np.asarray(classes[np.argmax(probs, axis=1)], dtype=int)
        y_score: np.ndarray | None = probs[:, 1]
    elif hasattr(estimator, "decision_function"):
        y_score = np.asarray(estimator.decision_function(x_test), dtype=float)
        classes = np.asarray(estimator.classes_, dtype=int)
        y_pred = np.where(y_score > 0.0, classes[1], classes[0]).astype(int)
    else:
        y_pred = np.asarray(estimator.predict(x_test), dtype=int)
        y_score = None
    zd = cast(Any, 0)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=zd)),
        "recall": float(recall_score(y_test, y_pred, zero_division=zd)),
        "f1": float(f1_score(y_test, y_pred, zero_division=zd)),
        "roc_auc": float(roc_auc_score(y_test, y_score)) if y_score is not None else float("nan"),
    }
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    return metrics, y_pred, ((int(cm[0, 0]), int(cm[0, 1])), (int(cm[1, 0]), int(cm[1, 1])))


def train_evaluate_logistic(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_column: str | None = None,
    random_state: int = 42,
) -> BaselineMetrics:
    splits = prepare_splits(train_df, test_df, target_column=target_column)
    pipe = Pipeline(
        [
            ("prep", build_preprocessor(list(splits.num_cols), list(splits.cat_cols), scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=1000, random_state=int(random_state))),
        ]
    )
    pipe.fit(splits.x_train, splits.y_train)
    metrics, _, cm_tuple = score_binary_estimator(pipe, splits.x_test, splits.y_test)
    return BaselineMetrics(
        accuracy=round(metrics["accuracy"], 4),
        precision=round(metrics["precision"], 4),
        recall=round(metrics["recall"], 4),
        f1=round(metrics["f1"], 4),
        roc_auc=round(metrics["roc_auc"], 4),
        train_rows=len(train_df),
        test_rows=len(test_df),
        n_features=len(splits.num_cols) + len(splits.cat_cols),
        target_column=splits.target_column,
        confusion_matrix=cm_tuple,
    )
