import pandas as pd

from src.data.analysis import (
    AnalysisBundle,
    compute_min_subgroup_size,
    compute_numeric_shape_metrics,
    get_drivers,
)
from src.data.cleaning import CleaningResult


def test_run_full_analysis_and_no_fe_fields(
    eda_clean_and_analysis: tuple[pd.DataFrame, CleaningResult, AnalysisBundle],
) -> None:
    _, clean_res, result = eda_clean_and_analysis
    assert result.schema.target_column == "high_risk"
    assert not result.quality_audit.column_summary.empty
    assert not result.numeric_shape.empty
    assert not hasattr(result, "engineered_features")
    assert not hasattr(result, "selected_features")
    assert any("outlier rate" in note for note in result.synthetic_notes)
    assert len(get_drivers(result.schema, clean_res.data)) >= 1


def test_compute_min_subgroup_size() -> None:
    assert compute_min_subgroup_size(100) >= 5
    assert compute_min_subgroup_size(10000) == 100
    assert compute_min_subgroup_size(10) >= 5


def test_compute_numeric_shape_metrics(eda_df: pd.DataFrame) -> None:
    metrics = compute_numeric_shape_metrics(eda_df, ["area_ha", "yield_t_ha"])
    assert len(metrics) == 2
    assert set(metrics["column"]) == {"area_ha", "yield_t_ha"}
    assert "skewness" in metrics.columns
    assert "kurtosis" in metrics.columns
