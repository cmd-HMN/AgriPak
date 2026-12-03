from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.common.errors import InvalidArgumentError, TransformError
from src.model.baseline import build_preprocessor
from src.model.charts import generate_model_plots
from src.model.cli import main as model_cli_main
from src.model.comparison import (
    ModelSpec,
    default_model_specs,
    format_comparison_markdown,
    run_model_comparison,
    save_comparison_results,
)
from src.model.report import generate_model_reports


@pytest.fixture(scope="module")
def splits_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    for idx in range(150):
        low = 1 if idx % 3 == 0 else 0
        rain = float(rng.normal(260.0 if low else 760.0, 55.0))
        temp = float(rng.normal(28.0 if low else 21.0, 3.0))
        fert = 0 if low else 1
        irrig = 0 if (low and idx % 2 == 0) else 1
        inputs_used = fert + irrig
        rain_deficit = max(0.0, 500.0 - rain)
        rows.append(
            {
                "region": ["North", "South", "East", "West"][idx % 4],
                "soil_type": ["Loam", "Clay", "Silt"][idx % 3],
                "crop": ["Wheat", "Rice", "Cotton"][idx % 3],
                "weather_condition": ["Sunny", "Rainy", "Cloudy"][idx % 3],
                "rainfall_mm": rain,
                "temperature_c": temp,
                "days_to_harvest": 60 + (idx % 80),
                "fertilizer_used": fert,
                "irrigation_used": irrig,
                "inputs_used": inputs_used,
                "rain_deficit": rain_deficit,
                "deficit_x_noinputs": rain_deficit * (1 if inputs_used == 0 else 0),
                "rain_x_inputs": rain * inputs_used,
                "low_yield_risk": low,
            }
        )
    df = pd.DataFrame(rows)
    return df.iloc[:120].reset_index(drop=True), df.iloc[120:].reset_index(drop=True)


def _fast_specs() -> tuple[ModelSpec, ...]:
    return (
        ModelSpec(
            name="Logistic Regression",
            scale_numeric=True,
            estimator=LogisticRegression(max_iter=500, random_state=42),
        ),
        ModelSpec(
            name="Decision Tree",
            scale_numeric=False,
            estimator=DecisionTreeClassifier(random_state=42),
        ),
    )


def test_registry_scales_only_where_needed() -> None:
    specs = default_model_specs(random_state=42)
    assert len(specs) == 6
    by_name = {s.name: s for s in specs}
    assert by_name["Logistic Regression"].scale_numeric is True
    assert by_name["Linear SVM"].scale_numeric is True
    assert by_name["KNN (k=15)"].scale_numeric is True
    assert by_name["Decision Tree"].scale_numeric is False
    assert by_name["Random Forest"].scale_numeric is False
    assert by_name["Gradient Boosting"].scale_numeric is False

    with pytest.raises(TransformError):
        build_preprocessor([], [], scale_numeric=True)


def test_run_comparison_outputs_plots_and_reports(
    tmp_path: Path, splits_pair: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    train_df, test_df = splits_pair
    seen: list[str] = []
    bundle = run_model_comparison(
        train_df,
        test_df,
        target_column="low_yield_risk",
        n_splits=3,
        random_state=42,
        specs=_fast_specs(),
        on_model=seen.append,
    )
    assert seen == ["Logistic Regression", "Decision Tree"]
    assert len(bundle.comparison_df) == 2
    assert bundle.selected_model in {"Logistic Regression", "Decision Tree"}
    for col in (
        "cv_accuracy_mean",
        "cv_f1_std",
        "test_f1",
        "test_roc_auc",
        "f1_gap_cv_minus_test",
        "cv_test_flag",
        "overfit_flag",
    ):
        assert col in bundle.comparison_df.columns

    assets_dir = tmp_path / "assets"
    csv_path, md_path = save_comparison_results(bundle, assets_dir)
    assert csv_path.is_file()
    assert md_path.is_file()
    assert "| Model |" in format_comparison_markdown(bundle.comparison_df)

    plots = generate_model_plots(bundle, assets_dir)
    assert len(plots) == 3
    assert all(p.generated and p.path is not None and p.path.is_file() for p in plots)

    readme_path, fragment_path = generate_model_reports(
        bundle, plots, output_dir=tmp_path, assets_dir=assets_dir
    )
    assert readme_path.is_file()
    assert fragment_path.is_file()
    readme_text = readme_path.read_text(encoding="utf-8")
    assert "Model Selection & AgriPak Metric Justification" in readme_text
    assert "cv_metrics_comparison.png" in readme_text
    assert "selected_model_confusion_matrix.png" in readme_text


def test_comparison_validation_errors(
    splits_pair: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    train_df, test_df = splits_pair
    with pytest.raises(InvalidArgumentError):
        run_model_comparison(train_df, test_df, n_splits=1, specs=_fast_specs())
    bad_train = train_df.copy()
    bad_train.loc[0, "low_yield_risk"] = np.nan
    with pytest.raises(TransformError):
        run_model_comparison(
            bad_train,
            test_df,
            target_column="low_yield_risk",
            n_splits=3,
            specs=_fast_specs(),
        )


def test_model_cli_run_and_missing_dir(
    tmp_path: Path,
    splits_pair: tuple[pd.DataFrame, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_df, test_df = splits_pair
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir(parents=True)
    train_df.to_csv(splits_dir / "train.csv", index=False)
    test_df.to_csv(splits_dir / "test.csv", index=False)
    out_dir = tmp_path / "model_out"
    assets_dir = out_dir / "assets"
    log_dir = tmp_path / "log"
    monkeypatch.setattr(
        "src.model.comparison.default_model_specs", lambda random_state=42: _fast_specs()
    )

    rc = model_cli_main(
        [
            "run",
            "--input",
            str(splits_dir),
            "--output",
            str(out_dir),
            "--assets",
            str(assets_dir),
            "--cv-splits",
            "3",
            "--log-dir",
            str(log_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "README.md").is_file()
    assert (assets_dir / "fragments" / "model.md").is_file()
    assert (assets_dir / "model_comparison.csv").is_file()
    assert (assets_dir / "model_comparison.md").is_file()
    assert (assets_dir / "cv_metrics_comparison.png").is_file()

    missing_rc = model_cli_main(
        ["compare", "--input", str(tmp_path / "missing_splits"), "--log-dir", str(log_dir)]
    )
    assert missing_rc == 3

    help_proc = subprocess.run(
        [sys.executable, "-m", "src.model", "help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
