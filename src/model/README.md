<div align="center">

# AgriPak Model Comparison & Baseline

[Root](../../README.md) · [Data](../data/README.md) · [Preprocess](../preprocess/README.md) · **Model** · [Common](../common/README.md)

</div>

## Commands

| Command | Description |
| --- | --- |
| `run` | Run 5-fold CV + holdout test comparison, export CSV/MD, generate charts, and build `src/model/README.md` |
| `compare` | Run 5-fold CV + holdout test comparison and export `model_comparison.csv` & `model_comparison.md` |
| `plot` | Generate CV, CV-vs-test, and confusion matrix PNG charts into `--assets` |
| `report` | Generate charts, CSV/MD results, `src/model/README.md`, and `src/assets/fragments/model.md` |
| `baseline` | Train Logistic Regression baseline on `train.csv` and report holdout test metrics |
| `help` | Print Rich CLI help panel and options |

## Model Comparison Overview

- **Target Column:** `low_yield_risk`
- **Train / Test Split:** `40,000` train (`35.00%` positive) / `10,000` test (`35.00%` positive)
- **Features Used:** `13` (preprocessed inside `ColumnTransformer` per fold)
- **Cross-Validation:** Stratified `5`-fold CV on training split (`random_state=42`)
- **Selected Project Model:** **Logistic Regression**

## 5-Fold CV vs Holdout Test Results

| Model | CV Accuracy | CV Precision | CV Recall | CV F1 | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | F1 Gap (CV-Test) | CV-Test Flag | Train-CV F1 Gap | Overfit Flag |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| Logistic Regression | 0.9208 ± 0.0027 | 0.8931 ± 0.0036 | 0.8790 ± 0.0086 | 0.8860 ± 0.0043 | 0.9192 | 0.8895 | 0.8783 | 0.8838 | 0.9774 | +0.0021 | OK | +0.0002 | OK |
| Linear SVM | 0.9207 ± 0.0032 | 0.8956 ± 0.0039 | 0.8754 ± 0.0092 | 0.8854 ± 0.0051 | 0.9189 | 0.8910 | 0.8754 | 0.8831 | 0.9774 | +0.0022 | OK | +0.0001 | OK |
| Gradient Boosting | 0.9195 ± 0.0026 | 0.8869 ± 0.0053 | 0.8826 ± 0.0087 | 0.8847 ± 0.0040 | 0.9172 | 0.8822 | 0.8811 | 0.8816 | 0.9771 | +0.0031 | OK | +0.0063 | OK |
| Random Forest | 0.9168 ± 0.0016 | 0.8856 ± 0.0030 | 0.8754 ± 0.0051 | 0.8805 ± 0.0025 | 0.9152 | 0.8808 | 0.8763 | 0.8785 | 0.9749 | +0.0019 | OK | +0.1195 | OVERFIT |
| KNN (k=15) | 0.9133 ± 0.0026 | 0.8949 ± 0.0022 | 0.8525 ± 0.0077 | 0.8732 ± 0.0043 | 0.9116 | 0.8895 | 0.8534 | 0.8711 | 0.9703 | +0.0021 | OK | +0.0140 | OK |
| Decision Tree | 0.8832 ± 0.0024 | 0.8322 ± 0.0032 | 0.8347 ± 0.0100 | 0.8334 ± 0.0044 | 0.8831 | 0.8290 | 0.8391 | 0.8340 | 0.8730 | -0.0006 | OK | +0.1666 | OVERFIT |

![Stratified 5-Fold CV Performance (Mean ± 1 Std)](../assets/cv_metrics_comparison.png)

_Stratified 5-fold cross-validation accuracy, precision, recall, and F1 on the training split_

![CV vs Holdout Test Comparison (F1 & Recall)](../assets/cv_vs_test_comparison.png)

_Side-by-side 5-fold CV mean vs holdout test F1 and recall with delta annotations_

## CV vs Test Disagreement & Overfitting Audit

- **CV-vs-Test Flag Threshold:** `max_abs_cv_test_gap >= 0.0100`
- **Overfitting Flag Threshold:** `train_minus_cv_f1 >= 0.0300`

- **CV vs Test Disagreements:** None flagged — all models generalize consistently from CV to holdout test.
- **Overfit Flag — Random Forest:** Train F1 `1.0000` vs CV F1 `0.8805` (`+0.1195` gap) due to unpruned leaf memorization.
- **Overfit Flag — Decision Tree:** Train F1 `1.0000` vs CV F1 `0.8334` (`+0.1666` gap) due to unpruned leaf memorization.

## Model Selection & AgriPak Metric Justification

### Metric Priority (Missed Low-Yield Field vs False Alarm)

- **False Negative (Missed Low-Yield Field — High Cost):** Missing a genuinely at-risk field (`low_yield_risk = 1`) leaves farmers without early irrigation, fertilizer, or credit intervention, risking full-season harvest loss.
- **False Positive (False Alarm — Lower Cost):** Flagging a healthy field (`low_yield_risk = 0`) triggers a low-cost agronomic check. False alarms still consume extension-agent capacity, so Precision cannot be ignored.
- **Decision Rule:** Prioritize **F1** (balancing **Recall** and **Precision** on `low_yield_risk = 1`) alongside **ROC-AUC** for probability-threshold tuning.

### Selected Project Model: **Logistic Regression**

- **5-Fold CV:** F1 `0.8860 ± 0.0043`, Recall `0.8790 ± 0.0086`, Precision `0.8931 ± 0.0036`, Accuracy `0.9208 ± 0.0027`.
- **Holdout Test:** F1 `0.8838`, Recall `0.8783`, Precision `0.8895`, Accuracy `0.9192`, ROC-AUC `0.9774`.
- **Generalization:** CV-to-Test F1 gap `+0.0021` (`OK`), Train-to-CV F1 gap `+0.0002` (`OK`).
- **Holdout Confusion Matrix:** `TN=6,118`, `FP=382`, `FN=426`, `TP=3,074`.
- **Why It Wins:** Delivers top F1 and ROC-AUC with minimal variance, calibrated probabilities (`predict_proba`) for lowering the decision threshold when higher Recall is needed, fast training, and interpretable weights.

![Holdout Test Confusion Matrix (Selected Model)](../assets/selected_model_confusion_matrix.png)

_Holdout test confusion matrix for the selected AgriPak project model_

## Run

```bash
uv run python -m src.model run --input data/splits --target low_yield_risk --output src/model --assets src/assets
uv run python -m src.model compare --input data/splits --target low_yield_risk --assets src/assets
uv run python -m src.model baseline --input data/splits --target low_yield_risk
```

## Exit Codes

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
