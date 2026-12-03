from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.common.errors import InvalidArgumentError, TransformError
from src.common.io import save_dataframe
from src.common.schema import DatasetSchema, extract_binary_target, infer_schema
from src.common.validation import require_non_empty


@dataclass(frozen=True)
class SplitResult:
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    target_column: str
    test_size: float
    random_state: int
    train_positive_rate: float
    test_positive_rate: float
    train_path: Path | None = None
    test_path: Path | None = None


def split_train_test(
    df: pd.DataFrame,
    target_column: str | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    schema: DatasetSchema | None = None,
) -> SplitResult:
    require_non_empty(df, "df")
    if not (0.0 < float(test_size) < 1.0):
        raise InvalidArgumentError(
            f"test_size must be strictly between 0 and 1, got {test_size}"
        )
    if target_column and target_column in df.columns:
        target = target_column
    else:
        active = schema or infer_schema(df, target_column=target_column)
        target = target_column or active.target_column
    if not target or target not in df.columns:
        raise TransformError(
            "Could not identify target column for stratified train-test split."
        )
    y = extract_binary_target(df, target)
    if bool(y.isna().any()) or y.nunique() < 2 or int(y.value_counts().min()) < 2:
        raise TransformError(
            f"Target column '{target}' needs at least 2 classes with >=2 samples each and no NaNs for stratified split."
        )
    y_arr = y.to_numpy(dtype=float)
    train_raw, test_raw, y_train, y_test = train_test_split(
        df,
        y_arr,
        test_size=float(test_size),
        random_state=int(random_state),
        stratify=y_arr,
    )
    return SplitResult(
        train_df=cast(pd.DataFrame, train_raw).reset_index(drop=True),
        test_df=cast(pd.DataFrame, test_raw).reset_index(drop=True),
        target_column=target,
        test_size=float(test_size),
        random_state=int(random_state),
        train_positive_rate=round(float(np.mean(y_train)), 4),
        test_positive_rate=round(float(np.mean(y_test)), 4),
    )


def save_train_test_split(
    result: SplitResult,
    output_dir: Path,
    source_input: Path | None = None,
) -> SplitResult:
    out_dir = Path(output_dir)
    return replace(
        result,
        train_path=save_dataframe(
            result.train_df, out_dir / "train.csv", source_input=source_input
        ),
        test_path=save_dataframe(
            result.test_df, out_dir / "test.csv", source_input=source_input
        ),
    )
