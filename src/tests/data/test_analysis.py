import pandas as pd

from src.common.schema import infer_schema, resolve_drivers
from src.data.analysis import (
    compute_min_subgroup_size,
    compute_numeric_shape_metrics,
    get_drivers,
    run_full_analysis,
)


def test_run_full_analysis_and_no_fe_fields(eda_df: pd.DataFrame) -> None:
    schema = resolve_drivers(eda_df, infer_schema(eda_df))
    result = run_full_analysis(eda_df, schema)
    assert result.schema.target_column == "high_risk"
    assert not result.quality_audit.column_summary.empty
    assert not result.numeric_shape.empty
    assert not hasattr(result, "engineered_features")
    assert not hasattr(result, "selected_features")
    assert any("outlier rate" in note for note in result.synthetic_notes)
    assert len(get_drivers(schema, eda_df)) >= 1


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
