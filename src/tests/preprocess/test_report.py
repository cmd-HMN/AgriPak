import re
from pathlib import Path

from src.preprocess.charts import generate_preprocess_plots
from src.preprocess.pipeline import PreprocessBundle
from src.preprocess.report import generate_preprocess_reports


def test_preprocess_report_single_source_of_truth(
    tmp_path: Path, prep_bundle: PreprocessBundle
) -> None:
    prep_dir = tmp_path / "preprocess"
    assets_dir = prep_dir / "assets"
    artifacts = generate_preprocess_plots(prep_bundle, assets_dir)
    readme_path, frag_path = generate_preprocess_reports(
        bundle=prep_bundle,
        plots=artifacts,
        output_dir=prep_dir,
        asset_prefix="assets",
        combined_report_path=None,
    )
    frag_text = frag_path.read_text(encoding="utf-8")
    readme_text = readme_path.read_text(encoding="utf-8")
    assert "Preprocessing & Feature Engineering" in readme_text
    assert len(frag_text) > 0
    matches = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme_text)
    assert len(matches) > 0
    for match in matches:
        assert (readme_path.parent / match).exists()
