from pathlib import Path

from src.common.io import ensure_directory, write_text_file
from src.common.plotting import PlotArtifact
from src.common.report import (
    COMBINED_REPORT_PATH,
    PREPROCESS_FRAGMENT_PATH,
    append_markdown_table,
    assemble_combined_report,
    relative_asset_prefix,
    render_exit_code_table,
    render_plot_markdown,
    write_fragment,
)
from src.common.validation import UNIDENTIFIED
from src.preprocess.pipeline import PreprocessBundle

_README_HEADER = """<div align="center">

# AgriPak Preprocessing & Feature Engineering

[Root](../../README.md) · [Data](../data/README.md) · **Preprocess** · [Model](../model/README.md) · [Common](../common/README.md)

</div>

## Pipeline Order

1. `infer_schema` (dynamic column/target/driver detection)
2. `engineer_features` (binary signal sum, driver deficit, interactions)
3. `select_features` (Spearman & Cramer's V filtering)
4. `encode_categorical_columns` & `scale_numeric_columns`
5. `evaluate_feature_sets` (5-fold StratifiedKFold ROC-AUC + ablation)
"""

_README_FOOTER_TMPL = """## Run

```bash
uv run python -m src.preprocess run --input data/raw --output src/preprocess --assets src/assets
uv run python -m src.preprocess evaluate --input data/raw
uv run python -m src.preprocess plot --input data/raw --assets src/assets
```

{exit_codes}

## License

MIT
"""


def render_preprocess_sections(
    bundle: PreprocessBundle, plots: list[PlotArtifact], asset_prefix: str
) -> str:
    plot_map = {art.plot_id: art for art in plots}
    eng, sel, ev = bundle.engineered, bundle.selection, bundle.evaluation
    driver = eng.primary_driver or UNIDENTIFIED
    lines = [
        "## Preprocessing & Feature Engineering",
        "",
        f"- **Rows / Columns:** `{len(bundle.raw_df):,}` rows, `{bundle.raw_df.shape[1]}` raw columns -> `{bundle.processed_df.shape[1]}` processed columns",
        f"- **Primary Driver:** `{driver}` (inferred risk floor threshold: `{eng.risk_floor_threshold:.2f}`)",
        f"- **Binary Signal Columns ({len(eng.binary_signal_cols)}):** `{', '.join(eng.binary_signal_cols) or UNIDENTIFIED}`",
        f"- **Engineered Features ({len(eng.engineered_cols)}):** `{', '.join(eng.engineered_cols)}`",
        "",
        "### Engineered Feature Definitions",
        "",
        f"1. `{eng.signal_sum_col}`: Row-wise sum of active binary risk flags (`{len(eng.binary_signal_cols)}` columns), capturing cumulative risk.",
        f"2. `{eng.deficit_col}`: `max(0, {eng.risk_floor_threshold:.2f} - {driver})`, isolating shortfall below the positive-class median.",
        f"3. `{eng.deficit_x_zero_col}`: Interaction `{eng.deficit_col} * I({eng.signal_sum_col} == 0)`, capturing silent-risk cases.",
        f"4. `{eng.driver_x_sum_col}`: Interaction `{driver} * {eng.signal_sum_col}`, scaling driver magnitude by active flag count.",
        "",
    ]

    def _add_plots(*pids: str) -> None:
        for pid in pids:
            if pid in plot_map:
                lines.extend(render_plot_markdown(plot_map, plot_id=pid, fallback_title=pid, asset_prefix=asset_prefix))

    _add_plots("engineered_features", "signal_sum_risk", "driver_by_signal_curves")
    lines.extend([
        "## Feature Selection & Transformation Summary",
        "",
        f"- **Selected Features ({len(sel.selected_features)}):** `{', '.join(sel.selected_features) or UNIDENTIFIED}`",
        f"- **Dropped Noise Features ({len(sel.dropped_features)}):** `{', '.join(sel.dropped_features) or 'None'}`",
        f"- **Encoding (`{bundle.encoding.method}`):** `{len(bundle.encoding.source_columns)}` categorical -> `{len(bundle.encoding.encoded_columns)}` encoded columns",
        f"- **Scaling (`{bundle.scaling.method}`):** `{len(bundle.scaling.scaled_columns)}` numeric columns (`{len(bundle.scaling.zero_variance_columns)}` zero-variance)",
        "",
    ])
    append_markdown_table(lines, "Selection Manifest", sel.manifest)
    lines.extend([
        f"## {ev.n_splits}-Fold Stratified CV & Ablation",
        "",
        f"- **Primary Driver Ablation Delta (HGB):** `{ev.ablation_delta:+.4f}` ROC-AUC",
        f"- **Noise Removal Lift (HGB):** `{ev.noise_lift:+.4f}` ROC-AUC",
        "",
    ])
    append_markdown_table(lines, "Cross-Validation Results", ev.cv_table)
    _add_plots("cv_model_comparison")
    return "\n".join(lines).strip() + "\n"


def generate_preprocess_reports(
    bundle: PreprocessBundle,
    plots: list[PlotArtifact],
    output_dir: Path,
    asset_prefix: str,
    combined_report_path: Path | None = COMBINED_REPORT_PATH,
) -> tuple[Path, Path]:
    ensure_directory(output_dir)
    readme_path = output_dir / "README.md"
    has_combined = combined_report_path is not None
    target_fragment = PREPROCESS_FRAGMENT_PATH if has_combined else output_dir / "fragments" / "preprocess.md"
    frag_prefix = relative_asset_prefix(output_dir / asset_prefix, combined_report_path.parent) if combined_report_path is not None else asset_prefix
    body = render_preprocess_sections(bundle, plots, asset_prefix)
    frag_body = body if frag_prefix == asset_prefix else render_preprocess_sections(bundle, plots, frag_prefix)
    footer = _README_FOOTER_TMPL.format(exit_codes=render_exit_code_table())
    write_text_file(f"{_README_HEADER}\n{body}\n{footer}", readme_path)
    write_fragment(
        f"{frag_body}\n---\n\nFull preprocessing documentation: [`src/preprocess/README.md`](../preprocess/README.md)\n",
        target_fragment,
    )
    if combined_report_path is not None:
        assemble_combined_report(output_path=combined_report_path, preprocess_fragment_path=target_fragment)
    return readme_path, target_fragment
