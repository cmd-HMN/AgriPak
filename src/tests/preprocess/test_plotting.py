from pathlib import Path

import pandas as pd

from src.preprocess.charts import generate_preprocess_plots
from src.preprocess.pipeline import PreprocessBundle, run_preprocess_pipeline


def test_generate_preprocess_plots_4_artifacts(
    tmp_path: Path, prep_bundle: PreprocessBundle
) -> None:
    artifacts = generate_preprocess_plots(prep_bundle, tmp_path / "assets")
    assert len(artifacts) == 4
    generated = [a for a in artifacts if a.generated and a.path is not None]
    assert len(generated) == 4
    assert all(a.path is not None and a.path.suffix == ".png" for a in generated)


def test_generate_preprocess_plots_skips_unidentified(tmp_path: Path) -> None:
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [5, 6, 7, 8]})
    result = run_preprocess_pipeline(df, n_splits=2)
    artifacts = generate_preprocess_plots(result, tmp_path / "assets_unid")
    assert len(artifacts) == 4
    assert any(a.skip_reason is not None for a in artifacts)
