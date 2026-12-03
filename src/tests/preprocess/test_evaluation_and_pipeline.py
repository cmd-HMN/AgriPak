import pandas as pd

from src.common.schema import infer_schema
from src.preprocess.features import select_features
from src.preprocess.pipeline import PreprocessBundle, evaluate_feature_sets


def test_run_ablation_study(prep_df: pd.DataFrame) -> None:
    df = pd.concat([prep_df, prep_df], ignore_index=True)
    schema = infer_schema(df)
    selection = select_features(df, schema=schema)
    ev = evaluate_feature_sets(df, schema=schema, selection=selection, n_splits=3)
    assert not ev.cv_table.empty
    assert "feature_set" in ev.cv_table.columns
    assert "logreg_roc_auc" in ev.cv_table.columns
    assert "hgb_roc_auc" in ev.cv_table.columns


def test_run_preprocessing_pipeline(prep_bundle: PreprocessBundle) -> None:
    assert len(prep_bundle.processed_df) == len(prep_bundle.raw_df)
    assert not prep_bundle.evaluation.cv_table.empty
