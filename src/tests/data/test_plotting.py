from pathlib import Path

import pandas as pd

from src.common.schema import infer_schema, resolve_drivers
from src.data.analysis import AnalysisBundle, run_full_analysis
from src.data.cleaning import CleaningResult
from src.data.plots_interactions import generate_all_plots


def test_generate_all_plots_produces_14_artifacts(
    tmp_path: Path,
    eda_clean_and_analysis: tuple[pd.DataFrame, CleaningResult, AnalysisBundle],
) -> None:
    _, clean_res, result = eda_clean_and_analysis
    artifacts = generate_all_plots(clean_res.data, result, tmp_path / "assets")
    assert len(artifacts) == 14
    by_id = {a.plot_id: a for a in artifacts}
    assert by_id["pairwise_risk_heatmaps"].generated


def test_generate_all_plots_skips_when_unidentified(tmp_path: Path) -> None:
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [5, 6, 7, 8]})
    schema = resolve_drivers(df, infer_schema(df))
    result = run_full_analysis(df, schema)
    artifacts = generate_all_plots(df, result, tmp_path / "assets_unid")
    assert len(artifacts) == 14
    assert any(a.skip_reason is not None for a in artifacts)
