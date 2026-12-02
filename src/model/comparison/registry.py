from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.common.core.errors import TransformError


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    scale_numeric: bool
    estimator: Any


def default_model_specs(random_state: int = 42) -> tuple[ModelSpec, ...]:
    seed = int(random_state)
    return (
        ModelSpec(
            name="Logistic Regression",
            family="Linear",
            scale_numeric=True,
            estimator=LogisticRegression(max_iter=1000, random_state=seed),
        ),
        ModelSpec(
            name="Decision Tree",
            family="Single Tree",
            scale_numeric=False,
            estimator=DecisionTreeClassifier(random_state=seed),
        ),
        ModelSpec(
            name="Random Forest",
            family="Bagging Ensemble",
            scale_numeric=False,
            estimator=RandomForestClassifier(
                n_estimators=200, random_state=seed, n_jobs=-1
            ),
        ),
        ModelSpec(
            name="Gradient Boosting",
            family="Boosting Ensemble",
            scale_numeric=False,
            estimator=GradientBoostingClassifier(random_state=seed),
        ),
        ModelSpec(
            name="Linear SVM",
            family="Margin / Linear",
            scale_numeric=True,
            estimator=LinearSVC(random_state=seed),
        ),
        ModelSpec(
            name="KNN (k=15)",
            family="Distance-Based",
            scale_numeric=True,
            estimator=KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
        ),
    )


def build_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
    scale_numeric: bool,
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


def build_model_pipelines(
    num_cols: list[str],
    cat_cols: list[str],
    random_state: int = 42,
    specs: tuple[ModelSpec, ...] | None = None,
) -> dict[str, Pipeline]:
    active_specs = specs if specs is not None else default_model_specs(random_state)
    return {
        spec.name: Pipeline(
            [
                (
                    "prep",
                    build_preprocessor(
                        num_cols, cat_cols, scale_numeric=spec.scale_numeric
                    ),
                ),
                ("clf", spec.estimator),
            ]
        )
        for spec in active_specs
    }
