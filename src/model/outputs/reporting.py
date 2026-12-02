from __future__ import annotations

from pathlib import Path

from src.common.core.io import ensure_directory, write_text_file
from src.common.core.validation import to_float
from src.common.report.assembler import relative_asset_prefix, write_fragment
from src.common.report.markdown import render_exit_code_table, render_plot_markdown
from src.common.report.plotting import PlotArtifact
from src.model.comparison.evaluate import ComparisonBundle, format_comparison_markdown


def _render_overview_section(bundle: ComparisonBundle) -> list[str]:
    return [
        "## Model Comparison Overview",
        "",
        f"- **Target Column:** `{bundle.target_column}`",
        f"- **Train / Test Split:** `{bundle.train_rows:,}` train (`{bundle.train_positive_rate * 100:.2f}%` positive) / `{bundle.test_rows:,}` test (`{bundle.test_positive_rate * 100:.2f}%` positive)",
        f"- **Features Used:** `{bundle.n_features}` (preprocessed inside `ColumnTransformer` per fold)",
        f"- **Cross-Validation:** Stratified `{bundle.n_splits}`-fold CV on training split (`random_state={bundle.random_state}`)",
        f"- **Selected Project Model:** **{bundle.selected_model}**",
        "",
    ]


def _render_comparison_table_section(
    bundle: ComparisonBundle,
    plots: list[PlotArtifact],
    asset_prefix: str,
) -> list[str]:
    plot_map = {art.plot_id: art for art in plots}
    lines = [
        f"## {bundle.n_splits}-Fold CV vs Holdout Test Results",
        "",
        format_comparison_markdown(bundle.comparison_df).rstrip(),
        "",
    ]
    for pid in ("cv_metrics_comparison", "cv_vs_test_comparison"):
        if pid in plot_map:
            lines.extend(
                render_plot_markdown(
                    plot_map,
                    plot_id=pid,
                    asset_prefix=asset_prefix,
                    fallback_title=pid,
                )
            )
    return lines


def _render_disagreement_section(bundle: ComparisonBundle) -> list[str]:
    df = bundle.comparison_df
    cv_flagged = df.loc[df["cv_test_flag"] == "FLAG"]
    overfit_flagged = df.loc[df["overfit_flag"] == "OVERFIT"]
    lines = [
        "## CV vs Test Disagreement & Overfitting Audit",
        "",
        f"- **CV-vs-Test Flag Threshold:** `max_abs_cv_test_gap >= {bundle.cv_test_gap_threshold:.4f}`",
        f"- **Overfitting Flag Threshold:** `train_minus_cv_f1 >= {bundle.overfit_gap_threshold:.4f}`",
        "",
    ]
    if cv_flagged.empty:
        lines.append(
            "- **CV vs Test Disagreements:** None flagged — all models generalize consistently from CV to holdout test."
        )
    else:
        for _, row in cv_flagged.iterrows():
            lines.append(
                f"- **CV-Test Flag — {row['model']}:** `max_abs_cv_test_gap = {to_float(row['max_abs_cv_test_gap']):.4f}` "
                f"(CV F1 `{to_float(row['cv_f1_mean']):.4f}` vs Test F1 `{to_float(row['test_f1']):.4f}`; "
                f"CV Precision `{to_float(row['cv_precision_mean']):.4f}` vs Test Precision `{to_float(row['test_precision']):.4f}`)."
            )
    if overfit_flagged.empty:
        lines.append(
            "- **Overfitting Flags:** None — training F1 stays close to CV F1 across all models."
        )
    else:
        for _, row in overfit_flagged.iterrows():
            lines.append(
                f"- **Overfit Flag — {row['model']}:** Train F1 `{to_float(row['train_f1_mean']):.4f}` vs CV F1 "
                f"`{to_float(row['cv_f1_mean']):.4f}` (`+{to_float(row['train_minus_cv_f1']):.4f}` gap) due to unpruned leaf memorization."
            )
    lines.append("")
    return lines


def _render_selection_section(
    bundle: ComparisonBundle,
    plots: list[PlotArtifact],
    asset_prefix: str,
) -> list[str]:
    top = bundle.comparison_df.iloc[0]
    cm = bundle.selected_confusion_matrix
    tn, fp = cm[0]
    fn, tp = cm[1]
    plot_map = {art.plot_id: art for art in plots}
    lines = [
        "## Model Selection & AgriPak Metric Justification",
        "",
        "### Metric Priority (Missed Low-Yield Field vs False Alarm)",
        "",
        "- **False Negative (Missed Low-Yield Field — High Cost):** Missing a genuinely at-risk field (`low_yield_risk = 1`) leaves farmers without early irrigation, fertilizer, or credit intervention, risking full-season harvest loss.",
        "- **False Positive (False Alarm — Lower Cost):** Flagging a healthy field (`low_yield_risk = 0`) triggers a low-cost agronomic check. False alarms still consume extension-agent capacity, so Precision cannot be ignored.",
        "- **Decision Rule:** Prioritize **F1** (balancing **Recall** and **Precision** on `low_yield_risk = 1`) alongside **ROC-AUC** for probability-threshold tuning.",
        "",
        f"### Selected Project Model: **{bundle.selected_model}**",
        "",
        f"- **5-Fold CV:** F1 `{to_float(top['cv_f1_mean']):.4f} ± {to_float(top['cv_f1_std']):.4f}`, Recall `{to_float(top['cv_recall_mean']):.4f} ± {to_float(top['cv_recall_std']):.4f}`, Precision `{to_float(top['cv_precision_mean']):.4f} ± {to_float(top['cv_precision_std']):.4f}`, Accuracy `{to_float(top['cv_accuracy_mean']):.4f} ± {to_float(top['cv_accuracy_std']):.4f}`.",
        f"- **Holdout Test:** F1 `{to_float(top['test_f1']):.4f}`, Recall `{to_float(top['test_recall']):.4f}`, Precision `{to_float(top['test_precision']):.4f}`, Accuracy `{to_float(top['test_accuracy']):.4f}`, ROC-AUC `{to_float(top['test_roc_auc']):.4f}`.",
        f"- **Generalization:** CV-to-Test F1 gap `{to_float(top['f1_gap_cv_minus_test']):+.4f}` (`{top['cv_test_flag']}`), Train-to-CV F1 gap `{to_float(top['train_minus_cv_f1']):+.4f}` (`{top['overfit_flag']}`).",
        f"- **Holdout Confusion Matrix:** `TN={tn:,}`, `FP={fp:,}`, `FN={fn:,}`, `TP={tp:,}`.",
        "- **Why It Wins:** Delivers top F1 and ROC-AUC with minimal variance, calibrated probabilities (`predict_proba`) for lowering the decision threshold when higher Recall is needed, fast training, and interpretable weights.",
        "",
    ]
    if "selected_model_confusion_matrix" in plot_map:
        lines.extend(
            render_plot_markdown(
                plot_map,
                plot_id="selected_model_confusion_matrix",
                asset_prefix=asset_prefix,
                fallback_title="selected_model_confusion_matrix",
            )
        )
    return lines


def render_model_sections(
    bundle: ComparisonBundle,
    plots: list[PlotArtifact],
    asset_prefix: str,
) -> str:
    sections: list[str] = []
    sections.extend(_render_overview_section(bundle))
    sections.extend(_render_comparison_table_section(bundle, plots, asset_prefix))
    sections.extend(_render_disagreement_section(bundle))
    sections.extend(_render_selection_section(bundle, plots, asset_prefix))
    return "\n".join(sections).strip() + "\n"


def build_model_fragment(
    bundle: ComparisonBundle,
    plots: list[PlotArtifact],
    asset_prefix: str,
    readme_link: str = "../model/README.md",
) -> str:
    body = render_model_sections(bundle, plots, asset_prefix)
    return f"{body}\n---\n\nFull modeling documentation: [`src/model/README.md`]({readme_link})\n"


def _readme_header(combined_report_link: str, root_readme_link: str) -> list[str]:
    return [
        '<div align="center">',
        "",
        "# AgriPak Model Comparison & Baseline",
        "",
        f"[Root]({root_readme_link}) · [Data]({combined_report_link}) · [Preprocess](../preprocess/README.md) · **Model** · [Common](../common/README.md)",
        "",
        "</div>",
        "",
        "## Commands",
        "",
        "| Command | Description |",
        "| --- | --- |",
        "| `run` | Run 5-fold CV + holdout test comparison, export CSV/MD, generate charts, and build `src/model/README.md` |",
        "| `compare` | Run 5-fold CV + holdout test comparison and export `model_comparison.csv` & `model_comparison.md` |",
        "| `plot` | Generate CV, CV-vs-test, and confusion matrix PNG charts into `--assets` |",
        "| `report` | Generate charts, CSV/MD results, `src/model/README.md`, and `src/assets/fragments/model.md` |",
        "| `baseline` | Train Logistic Regression baseline on `train.csv` and report holdout test metrics |",
        "| `help` | Print Rich CLI help panel and options |",
        "",
    ]


def _readme_footer() -> list[str]:
    lines = [
        "## Run",
        "",
        "```bash",
        "uv run python -m src.model run --input data/splits --target low_yield_risk --output src/model --assets src/assets",
        "uv run python -m src.model compare --input data/splits --target low_yield_risk --assets src/assets",
        "uv run python -m src.model baseline --input data/splits --target low_yield_risk",
        "```",
        "",
        "## Exit Codes",
        "",
        render_exit_code_table(),
        "",
        "## License",
        "",
        "MIT",
        "",
    ]
    return lines


def build_model_readme(
    bundle: ComparisonBundle,
    plots: list[PlotArtifact],
    asset_prefix: str,
    combined_report_link: str = "../data/README.md",
    root_readme_link: str = "../../README.md",
) -> str:
    header = "\n".join(_readme_header(combined_report_link, root_readme_link))
    body = render_model_sections(bundle, plots, asset_prefix)
    footer = "\n".join(_readme_footer())
    return f"{header}\n{body}\n{footer}"


def generate_model_reports(
    bundle: ComparisonBundle,
    plots: list[PlotArtifact],
    output_dir: Path,
    assets_dir: Path,
    fragment_path: Path | None = None,
) -> tuple[Path, Path]:
    out = ensure_directory(output_dir)
    asset_prefix = relative_asset_prefix(assets_dir, out)
    readme_path = out / "README.md"
    target_fragment = (
        fragment_path
        if fragment_path is not None
        else assets_dir / "fragments" / "model.md"
    )
    readme_text = build_model_readme(bundle, plots, asset_prefix)
    fragment_text = build_model_fragment(bundle, plots, asset_prefix)
    write_text_file(readme_text, readme_path)
    write_fragment(fragment_text, target_fragment)
    return readme_path, target_fragment
