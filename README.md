# Diabetic Patient 30-Day Hospital Readmission Risk Prediction

Predicting unplanned 30-day hospital readmission (`<30`) for diabetic patients using Multi-Layer Perceptrons (MLPs) and conventional machine learning baselines on the UCI Diabetes 130-US Hospitals dataset.

**Author:** Berkay Çakaroğlu (23291152)  
**Course:** COM4573 — Artificial Neural Networks, Department of Computer Engineering, Ankara University  
**Term:** Fall 2026–2027 (Week 11 Interim Progress)

## Overview

This project evaluates whether shallow and deeper regularized MLPs capture non-linear diagnosis, lab, and medication interactions better than conventional tabular baselines (`LogisticRegression` and `RandomForestClassifier`). Because only `11.39%` of encounters result in `<30` readmission, models are trained with class weighting and evaluated primarily using **PR-AUC**, alongside **ROC-AUC**, **macro-F1**, class-wise precision/recall, and confusion matrices.

## Repository Structure

```text
diabetes-readmission-ml/
├── .gitignore
├── requirements.txt
├── data_pipeline.py       # Dataset audit, cleaning, ICD-9 grouping, patient-level split, preprocessing
├── metrics_utils.py       # Shared metrics, validation-only threshold sweep, PR-curve plotting
├── train_baselines.py     # Logistic Regression & Random Forest baselines
├── train_ann.py           # Shallow MLP-A & deeper regularized MLP-B (PyTorch)
└── outputs/
    ├── baseline_metrics.json
    ├── ann_metrics.json
    ├── pr_curves_baselines_val.png
    └── pr_curves_val.png
```

Raw CSVs (`data/*.csv`) and binary model/prediction artifacts (`outputs/*.pt`, `outputs/*.npz`) are excluded via `.gitignore`.

## Setup and Dataset

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the **Diabetes 130-US Hospitals (1999–2008)** dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008).
3. Extract both CSV files into a `data/` folder in the repository root:
   ```text
   data/
   ├── diabetic_data.csv
   └── IDS_mapping.csv
   ```

## How to Run

Run the scripts in order from the repository root (paths are resolved relative to `data_pipeline.py`):

```bash
python data_pipeline.py
python train_baselines.py
python train_ann.py
```

* `data_pipeline.py` runs the dataset audit, preprocessing checks, and patient-level split verification.
* `train_baselines.py` trains `LogisticRegression` and `RandomForestClassifier` and saves metrics/plots to `outputs/`.
* `train_ann.py` trains `MLP-A` and `MLP-B` on CPU/GPU, saves best validation checkpoints locally, writes metrics, and generates the combined validation PR curve.

## Data Preparation and Leakage Prevention

* **At-discharge scope:** Tracking identifiers (`encounter_id`, `patient_nbr`) are excluded from features, and `2,423` expired/hospice transfer encounters (`discharge_disposition_id` `11, 13, 14, 19, 20, 21`) are removed, leaving **99,343 encounters across 69,990 unique patients** (`11,314` `<30` readmissions; `11.39%`).
* **Target:** Binary label (`1` = readmitted `<30` days; `0` = `>30` days or `NO`).
* **Missing data handling:** CSVs are loaded with `keep_default_na=False` so literal `'None'` values in `A1Cresult` and `max_glu_serum` remain `"not tested"` instead of `NaN`. Audited missingness (`>0%`): `weight` (`96.86%`), `medical_specialty` (`49.08%`), `payer_code` (`39.56%`), `race` (`2.23%`), `diag_3` (`1.40%`), `diag_2` (`0.35%`), `diag_1` (`0.02%`). Only `weight` exceeds `50%` and is dropped; remaining categorical missing values receive an explicit `'Missing'` category.
* **Diagnosis grouping & encoding:** ICD-9 codes (`diag_1`–`diag_3`) are mapped into 9 clinical categories (plus `'Missing'`). A `ColumnTransformer` (median `SimpleImputer` + `StandardScaler` on 8 numeric features; `OneHotEncoder(handle_unknown="ignore")` on categorical features) is fitted **strictly on the training split**, producing **272 encoded features**.
* **Patient-level stratified split (`seed=42`):** Grouped by `patient_nbr` so repeated encounters from the same patient never cross splits (zero overlap verified programmatically).

| Split | Encounters | Unique Patients | `<30` Positives | Positive Rate |
| :--- | ---: | ---: | ---: | ---: |
| Train (70%) | 69,635 | 48,993 | 7,909 | 11.36% |
| Validation (15%) | 14,810 | 10,498 | 1,710 | 11.55% |
| Test (15%, untouched) | 14,898 | 10,499 | 1,695 | 11.38% |
| **Total** | **99,343** | **69,990** | **11,314** | **11.39%** |

## Models

* **Logistic Regression (`scikit-learn`):** L2 penalty (`C=1.0`), `class_weight="balanced"`, `max_iter=1000`.
* **Random Forest (`scikit-learn`):** `n_estimators=100`, `class_weight="balanced"`, `random_state=42`.
* **MLP-A (Shallow Baseline, PyTorch):** `272 -> 32 (ReLU) -> 1` raw logit (`8,769` trainable parameters).
* **MLP-B (Deep Regularized, PyTorch):** `272 -> [128 -> BatchNorm -> LeakyReLU(0.01) -> Dropout(0.30)] -> [64] -> [32] -> 1` raw logit (`45,761` trainable parameters; `drop_last=True` during training).

Both MLPs are trained with `BCEWithLogitsLoss(pos_weight=7.805)` (mathematically equivalent to Sigmoid + weighted BCE), Adam (`lr=1e-3`), batch size `256`, max `40` epochs, and early stopping (`patience=7` on validation loss).

## Preliminary Results (Week 11 — Validation Set Only)

Validation set: `n = 14,810` encounters (`1,710` positive, `13,100` negative; no-skill PR-AUC = `0.1155`). Thresholds marked with `*` maximize macro-F1 on the validation set only. The held-out test set (`14,898` encounters) has **not** been evaluated yet.

| Model | PR-AUC | ROC-AUC | Threshold | Macro-F1 | Pos. Precision | Pos. Recall | Best Epoch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.2187 | 0.6691 | 0.50 | 0.5336 | 0.1877 | 0.5567 | — |
| Logistic Regression | 0.2187 | 0.6691 | 0.59* | 0.5796 | 0.2356 | 0.3357 | — |
| Random Forest | 0.2111 | 0.6610 | 0.50 | 0.5056 | 0.4233 | 0.0404 | — |
| Random Forest | 0.2111 | 0.6610 | 0.33* | 0.5766 | 0.2362 | 0.2994 | — |
| MLP-A (Shallow 32) | 0.2211 | **0.6756** | 0.50 | 0.5202 | 0.1834 | 0.6199 | 5 / 12 |
| MLP-A (Shallow 32) | 0.2211 | **0.6756** | 0.63* | 0.5834 | 0.2557 | 0.2813 | 5 / 12 |
| **MLP-B (Deep 128-64-32)** | **0.2249** | 0.6748 | 0.50 | 0.5071 | 0.1768 | 0.6398 | 6 / 13 |
| **MLP-B (Deep 128-64-32)** | **0.2249** | 0.6748 | 0.63* | **0.5894** | 0.2574 | 0.3193 | 6 / 13 |

![Validation Precision-Recall Curves](outputs/pr_curves_val.png)

* **Modest neural advantage:** `MLP-B` leads on PR-AUC (`0.2249`, ~`1.95x` the no-skill baseline) and tuned macro-F1 (`0.5894`), slightly ahead of Logistic Regression (`0.2187` PR-AUC).
* **Threshold sensitivity:** At default `0.50`, Random Forest misses most positives (`4.04%` recall), whereas `MLP-B` catches `63.98%` of positives at the cost of `5,093` false positives. Tuning `MLP-B` to `0.63` reduces false positives to `1,575` but increases missed readmissions (`616 -> 1,164`).
* **Early overfitting:** Validation loss rose after epochs `5` (`MLP-A`) and `6` (`MLP-B`), motivating stronger regularization tuning before final testing.

## Limitations and Project Status

* **Retrospective data:** The 1999–2008 administrative records predate current diabetes care guidelines and omit socioeconomic and post-discharge adherence variables. This project is an academic benchmark and requires external prospective validation prior to any clinical use.
* **Remaining work (Weeks 12–15):** Hyperparameter/regularization tuning and `payer_code` ablation, adding the final test-set evaluation script (`evaluate_test.py`) with frozen validation thresholds, ROC/calibration/confusion-matrix heatmaps, subgroup false-negative error analysis, and the final poster presentation.
