from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

from src.common.errors import TransformError
from src.common.schema import (
    DatasetSchema,
    extract_binary_target,
    infer_schema,
    resolve_drivers,
    series_to_float,
    series_to_text,
)
from src.common.validation import (
    UNIDENTIFIED,
    as_series,
    require_non_empty,
    to_numeric_series,
)
from src.preprocess.features import (
    EngineeredFeaturesResult,
    FeatureSelectionResult,
    engineer_features,
    select_features,
)


@dataclass(frozen=True)
class EncodingResult:
    df: pd.DataFrame
    source_columns: list[str]
    encoded_columns: list[str]
    method: str
    cardinality: dict[str, int]


@dataclass(frozen=True)
class ScalingResult:
    df: pd.DataFrame
    scaled_columns: list[str]
    zero_variance_columns: list[str]
    method: str
    means: dict[str, float]
    stds: dict[str, float]


@dataclass(frozen=True)
class EvaluationResult:
    cv_table: pd.DataFrame
    ablation_delta: float
    noise_lift: float
    n_splits: int
    feature_sets: dict[str, list[str]]


@dataclass(frozen=True)
class PreprocessBundle:
    raw_df: pd.DataFrame
    schema: DatasetSchema
    engineered: EngineeredFeaturesResult
    selection: FeatureSelectionResult
    encoding: EncodingResult
    scaling: ScalingResult
    evaluation: EvaluationResult
    processed_df: pd.DataFrame


_ENCODERS: dict[str, Callable[[], Any]] = {
    "onehot": lambda: OneHotEncoder(
        handle_unknown="ignore", sparse_output=False, dtype=np.float64
    ),
    "ordinal": lambda: OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.float64
    ),
}

_SCALERS: dict[str, Callable[[], Any]] = {
    "standard": StandardScaler,
    "robust": RobustScaler,
    "minmax": MinMaxScaler,
}


def build_categorical_encoder(method: str = "onehot") -> Any:
    key = method.strip().lower()
    if key not in _ENCODERS:
        raise TransformError(
            f"Unsupported encoding method: {method}. Available: {sorted(_ENCODERS)}"
        )
    return _ENCODERS[key]()


def build_numeric_scaler(method: str = "standard") -> Any:
    key = method.strip().lower()
    if key not in _SCALERS:
        raise TransformError(
            f"Unsupported scaling method: {method}. Available: {sorted(_SCALERS)}"
        )
    return _SCALERS[key]()


def encode_categorical_columns(
    df: pd.DataFrame, columns: list[str], method: str = "onehot"
) -> EncodingResult:
    require_non_empty(df, "df")
    cols = [c for c in columns if c in df.columns]
    if not cols:
        return EncodingResult(df.copy(), [], [], method, {})
    encoder = build_categorical_encoder(method)
    frame = pd.DataFrame(
        {c: series_to_text(as_series(df, c)) for c in cols}, index=df.index
    )
    cardinality = {c: int(as_series(frame, c).nunique(dropna=False)) for c in cols}
    try:
        transformed = encoder.fit_transform(frame)
    except Exception as exc:
        raise TransformError(
            f"Failed to encode columns {cols} with {method}: {exc}"
        ) from exc
    out_names = (
        list(encoder.get_feature_names_out(cols))
        if hasattr(encoder, "get_feature_names_out")
        else [f"{c}_enc" for c in cols]
    )
    encoded_df = pd.DataFrame(transformed, columns=out_names, index=df.index)
    return EncodingResult(
        df=pd.concat([df.drop(columns=cols), encoded_df], axis=1),
        source_columns=cols,
        encoded_columns=out_names,
        method=method.strip().lower(),
        cardinality=cardinality,
    )


def scale_numeric_columns(
    df: pd.DataFrame, columns: list[str], method: str = "standard"
) -> ScalingResult:
    require_non_empty(df, "df")
    build_numeric_scaler(method)
    cols = [c for c in columns if c in df.columns]
    key = method.strip().lower()
    if not cols:
        return ScalingResult(df.copy(), [], [], key, {}, {})
    zero_var: list[str] = []
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    out = df.copy()
    for col in cols:
        numeric = to_numeric_series(as_series(out, col))
        valid = numeric.dropna().to_numpy(dtype=float)
        std_val = float(np.std(valid)) if valid.size > 0 else 0.0
        means[col] = float(np.mean(valid)) if valid.size > 0 else 0.0
        stds[col] = std_val
        if std_val == 0.0:
            zero_var.append(col)
            out[col] = np.zeros(len(out), dtype=float)
        else:
            filled = numeric.fillna(float(np.median(valid)))
            scaled = (
                build_numeric_scaler(key)
                .fit_transform(filled.to_numpy(dtype=float).reshape(-1, 1))
                .ravel()
            )
            out[col] = np.nan_to_num(scaled, nan=0.0)
    return ScalingResult(out, cols, zero_var, key, means, stds)


def build_column_transformer(
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale_method: str = "standard",
    encode_method: str = "onehot",
) -> ColumnTransformer:
    transformers: list[tuple[str, object, list[str]]] = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", build_numeric_scaler(scale_method)),
                    ]
                ),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="constant", fill_value=UNIDENTIFIED),
                        ),
                        ("encoder", build_categorical_encoder(encode_method)),
                    ]
                ),
                categorical_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_logistic_pipeline(
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale_method: str = "standard",
    encode_method: str = "onehot",
    max_iter: int = 1000,
) -> Pipeline:
    return Pipeline(
        [
            (
                "preprocess",
                build_column_transformer(
                    numeric_cols, categorical_cols, scale_method, encode_method
                ),
            ),
            ("model", LogisticRegression(max_iter=max_iter, random_state=42)),
        ]
    )


def build_hgb_pipeline(
    numeric_cols: list[str],
    categorical_cols: list[str],
    encode_method: str = "ordinal",
) -> Pipeline:
    return Pipeline(
        [
            (
                "preprocess",
                build_column_transformer(
                    numeric_cols, categorical_cols, "standard", encode_method
                ),
            ),
            ("model", HistGradientBoostingClassifier(random_state=42, max_iter=100)),
        ]
    )


def _score_model(
    pipe: object, x: pd.DataFrame, y: pd.Series, cv: StratifiedKFold
) -> tuple[float, float]:
    if x.empty or x.shape[1] == 0:
        return 0.5, 0.0
    scores = cross_val_score(pipe, x, y, cv=cv, scoring="roc_auc")
    return float(np.mean(scores)), float(np.std(scores))


def _lookup_auc(table: pd.DataFrame, name: str) -> float:
    sub = table.loc[table["feature_set"] == name, "hgb_roc_auc"]
    return float(sub.iloc[0]) if not sub.empty else 0.5


def _prepare_eval_frame(
    df: pd.DataFrame, active: DatasetSchema, engineered: list[str]
) -> pd.DataFrame:
    work = df.copy()
    for col in dict.fromkeys(list(active.numeric_columns) + engineered):
        if col in work.columns:
            work[col] = to_numeric_series(as_series(work, col))
    for col in active.binary_columns:
        if col in work.columns:
            work[col] = series_to_float(as_series(work, col))
    for col in active.categorical:
        if col in work.columns:
            work[col] = series_to_text(as_series(work, col))
    return work


def _build_eval_feature_sets(
    active: DatasetSchema, selection: FeatureSelectionResult
) -> dict[str, list[str]]:
    raw_signal = (
        selection.selected_numeric
        + selection.selected_binary
        + selection.selected_categorical
    )
    engineered = list(selection.selected_engineered)
    raw_plus_eng = raw_signal + engineered
    all_raw = [
        c
        for c in list(active.numeric_columns)
        + list(active.binary_columns)
        + list(active.categorical)
        if c not in engineered and c != active.target_column
    ]
    return {
        "raw_signal": raw_signal,
        "engineered_only": engineered,
        "raw_plus_engineered": raw_plus_eng,
        "all_raw_features": all_raw,
        "ablation_no_primary_driver": [
            c for c in raw_plus_eng if c != active.primary_driver
        ],
    }


def evaluate_feature_sets(
    df: pd.DataFrame,
    schema: DatasetSchema | None = None,
    selection: FeatureSelectionResult | None = None,
    n_splits: int = 5,
) -> EvaluationResult:
    require_non_empty(df, "df")
    active = resolve_drivers(df, schema or infer_schema(df))
    empty_cols = [
        "feature_set",
        "n_features",
        "logreg_roc_auc",
        "logreg_std",
        "hgb_roc_auc",
        "hgb_std",
    ]
    if (
        not active.target_column
        or active.target_column not in df.columns
        or selection is None
    ):
        return EvaluationResult(
            pd.DataFrame(columns=empty_cols), 0.0, 0.0, n_splits, {}
        )
    y_raw = extract_binary_target(df, active.target_column)
    valid_mask = y_raw.notna()
    y = y_raw.loc[valid_mask]
    if y.nunique() < 2 or int(y.value_counts().min()) < 2:
        return EvaluationResult(
            pd.DataFrame(columns=empty_cols), 0.0, 0.0, n_splits, {}
        )
    n_splits = max(2, min(n_splits, int(y.value_counts().min())))
    feature_sets = _build_eval_feature_sets(active, selection)
    work = _prepare_eval_frame(
        df.loc[valid_mask], active, list(selection.selected_engineered)
    )
    cat_set = set(active.categorical)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    rows: list[dict[str, object]] = []
    for name, cols in feature_sets.items():
        valid_cols = [c for c in cols if c in work.columns]
        cat_cols = [c for c in valid_cols if c in cat_set]
        num_cols = [c for c in valid_cols if c not in cat_set]
        x = work.loc[:, valid_cols]
        lr_m, lr_s = _score_model(build_logistic_pipeline(num_cols, cat_cols), x, y, cv)
        hg_m, hg_s = _score_model(build_hgb_pipeline(num_cols, cat_cols), x, y, cv)
        rows.append(
            {
                "feature_set": name,
                "n_features": len(valid_cols),
                "logreg_roc_auc": round(lr_m, 4),
                "logreg_std": round(lr_s, 4),
                "hgb_roc_auc": round(hg_m, 4),
                "hgb_std": round(hg_s, 4),
            }
        )
    table = pd.DataFrame(rows)
    ablation_delta = round(
        _lookup_auc(table, "raw_plus_engineered")
        - _lookup_auc(table, "ablation_no_primary_driver"),
        4,
    )
    noise_lift = round(
        _lookup_auc(table, "raw_signal") - _lookup_auc(table, "all_raw_features"), 4
    )
    return EvaluationResult(table, ablation_delta, noise_lift, n_splits, feature_sets)


def run_preprocess_pipeline(
    df: pd.DataFrame,
    scale_method: str = "standard",
    encode_method: str = "onehot",
    min_spearman: float = 0.03,
    min_cramers_v: float = 0.05,
    n_splits: int = 5,
    run_cv: bool = True,
) -> PreprocessBundle:
    require_non_empty(df, "df")
    schema = infer_schema(df)
    engineered = engineer_features(df, schema)
    selection = select_features(
        engineered.df, schema, engineered.engineered_cols, min_spearman, min_cramers_v
    )
    encoding = encode_categorical_columns(
        engineered.df, selection.selected_categorical, method=encode_method
    )
    scaling = scale_numeric_columns(
        encoding.df,
        selection.selected_numeric + selection.selected_engineered,
        method=scale_method,
    )
    evaluation = evaluate_feature_sets(
        engineered.df, schema, selection if run_cv else None, n_splits=n_splits
    )
    return PreprocessBundle(
        df.copy(),
        schema,
        engineered,
        selection,
        encoding,
        scaling,
        evaluation,
        scaling.df,
    )
