<div align="center">

# AgriPak Preprocessing & Feature Engineering

[Root](../../README.md) · [Data](../data/README.md) · **Preprocess** · [Model](../model/README.md) · [Common](../common/README.md)

</div>

## Pipeline Order

1. `infer_schema` (dynamic column/target/driver detection)
2. `engineer_features` (binary signal sum, driver deficit, interactions)
3. `select_features` (Spearman & Cramer's V filtering)
4. `encode_categorical_columns` & `scale_numeric_columns`
5. `evaluate_feature_sets` (5-fold StratifiedKFold ROC-AUC + ablation)

## Preprocessing & Feature Engineering

- **Rows / Columns:** `50,000` rows, `10` raw columns -> `14` processed columns
- **Primary Driver:** `low_yield_risk` (inferred risk floor threshold: `0.00`)
- **Binary Signal Columns (2):** `irrigation_used, low_yield_risk`
- **Engineered Features (4):** `binary_signal_sum, driver_deficit, deficit_x_zero_signal, driver_x_signal_sum`

### Engineered Feature Definitions

1. `binary_signal_sum`: Row-wise sum of active binary risk flags (`2` columns), capturing cumulative risk.
2. `driver_deficit`: `max(0, 0.00 - low_yield_risk)`, isolating shortfall below the positive-class median.
3. `deficit_x_zero_signal`: Interaction `driver_deficit * I(binary_signal_sum == 0)`, capturing silent-risk cases.
4. `driver_x_signal_sum`: Interaction `low_yield_risk * binary_signal_sum`, scaling driver magnitude by active flag count.

![Engineered Feature Distributions](assets/engineered_features.png)

_Distributions of engineered risk signals_

![Target Rate by Binary Signal Sum](assets/signal_sum_risk.png)

_Positive rate across active binary flags_

![Primary Driver Risk Curves by Signal Sum](assets/driver_by_signal_curves.png)

_Primary driver risk curves_

## Feature Selection & Transformation Summary

- **Selected Features (5):** `low_yield_risk, binary_signal_sum, driver_deficit, deficit_x_zero_signal, driver_x_signal_sum`
- **Dropped Noise Features (8):** `rainfall_mm, temperature_c, days_to_harvest, irrigation_used, region, soil_type, crop, weather_condition`
- **Encoding (`onehot`):** `0` categorical -> `0` encoded columns
- **Scaling (`standard`):** `4` numeric columns (`2` zero-variance)

### Selection Manifest

| feature | decision | group | signal_metric | signal_value | reason |
| --- | --- | --- | --- | --- | --- |
| rainfall_mm | drop | numeric | spearman | -0.000 | noise: \|spearman\|=0.0001 < 0.03 |
| temperature_c | drop | numeric | spearman | -0.005 | noise: \|spearman\|=0.0050 < 0.03 |
| days_to_harvest | drop | numeric | spearman | -0.003 | noise: \|spearman\|=0.0029 < 0.03 |
| irrigation_used | drop | binary | spearman | 0.005 | noise: \|spearman\|=0.0048 < 0.03 |
| low_yield_risk | keep | binary | spearman | -0.334 | \|spearman\|=0.3342 >= 0.03 |
| region | drop | categorical | cramers_v | 0.015 | noise: cramers_v=0.0147 < 0.05 |
| soil_type | drop | categorical | cramers_v | 0.005 | noise: cramers_v=0.0055 < 0.05 |
| crop | drop | categorical | cramers_v | 0.010 | noise: cramers_v=0.0096 < 0.05 |
| weather_condition | drop | categorical | cramers_v | 0.006 | noise: cramers_v=0.0059 < 0.05 |
| binary_signal_sum | keep | engineered | spearman | -0.259 | domain_engineered_feature |
| driver_deficit | keep | engineered | spearman | 0.000 | domain_engineered_feature |
| deficit_x_zero_signal | keep | engineered | spearman | 0.000 | domain_engineered_feature |

## 5-Fold Stratified CV & Ablation

- **Primary Driver Ablation Delta (HGB):** `+0.0000` ROC-AUC
- **Noise Removal Lift (HGB):** `-0.0964` ROC-AUC

### Cross-Validation Results

| feature_set | n_features | logreg_roc_auc | logreg_std | hgb_roc_auc | hgb_std |
| --- | --- | --- | --- | --- | --- |
| raw_signal | 1 | 0.659 | 0.004 | 0.659 | 0.004 |
| engineered_only | 4 | 0.679 | 0.005 | 0.679 | 0.005 |
| raw_plus_engineered | 5 | 0.679 | 0.005 | 0.679 | 0.005 |
| all_raw_features | 9 | 0.755 | 0.004 | 0.756 | 0.003 |
| ablation_no_primary_driver | 4 | 0.679 | 0.005 | 0.679 | 0.005 |

![5-Fold CV ROC-AUC Comparison](assets/cv_model_comparison.png)

_5-fold CV ROC-AUC comparison_

## Run

```bash
uv run python -m src.preprocess run --input data/raw --output src/preprocess --assets src/preprocess/assets
uv run python -m src.preprocess evaluate --input data/raw
uv run python -m src.preprocess plot --input data/raw --assets src/preprocess/assets
```

| code | name | meaning |
| --- | --- | --- |
| 0 | EXIT_SUCCESS | Pipeline completed successfully |
| 2 | InvalidArgumentError | Invalid CLI or function argument |
| 3 | InputNotFoundError | Input file or directory not found |
| 4 | EmptyDataError | Input dataset is empty or has no remaining rows |
| 5 | MalformedDataError | Input file is malformed or unsupported |
| 6 | MissingColumnError | Required column is missing from dataset |
| 7 | AnalysisError | Statistical or modeling analysis failed |
| 8 | ReportWriteError | Failed to write output or create directory |
| 9 | TransformError | Preprocessing or feature transformation failed |
| 99 | EXIT_UNEXPECTED | Unexpected unhandled error |

## License

MIT
