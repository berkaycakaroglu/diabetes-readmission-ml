from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
DATA_PATH = DATA_DIR / "diabetic_data.csv"
IDS_MAPPING_PATH = DATA_DIR / "IDS_mapping.csv"

EXCLUDED_DISCHARGE_IDS = {"11", "13", "14", "19", "20", "21"}  # expired / hospice
ID_COLS = ["encounter_id", "patient_nbr"]
NOMINAL_ID_COLS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
DIAG_COLS = ["diag_1", "diag_2", "diag_3"]
NUMERIC_COLS = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]


def map_icd9_to_group(code) -> str:
    """Map ICD-9 diagnosis codes into 9 clinical categories (+ 'Missing')."""
    if pd.isna(code):
        return "Missing"
    s = str(code).strip()
    if not s or s == "?":
        return "Missing"
    if s.startswith(("V", "E", "v", "e")):
        return "Other"
    try:
        val = int(float(s))
    except ValueError:
        return "Other"

    if val == 250:
        return "Diabetes"
    if 390 <= val <= 459 or val == 785:
        return "Circulatory"
    if 460 <= val <= 519 or val == 786:
        return "Respiratory"
    if 520 <= val <= 579 or val == 787:
        return "Digestive"
    if 580 <= val <= 629 or val == 788:
        return "Genitourinary"
    if 710 <= val <= 739:
        return "Musculoskeletal"
    if 800 <= val <= 999:
        return "Injury"
    if 140 <= val <= 239:
        return "Neoplasms"
    return "Other"


def load_and_clean(csv_path: Path = DATA_PATH) -> Tuple[pd.DataFrame, Dict]:
    """Load diabetic_data.csv, audit missingness, filter hospice/death, group ICD-9."""
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Could not find {csv_path}. Make sure diabetic_data.csv is inside 'data/'."
        )

    # Keep literal 'None' in A1Cresult / max_glu_serum intact ("not tested").
    df = pd.read_csv(csv_path, keep_default_na=False, dtype=str)
    df = df.apply(lambda col: col.str.strip())
    df = df.replace({"?": np.nan, "": np.nan})

    raw_rows = len(df)
    raw_patients = df["patient_nbr"].nunique()

    # Exact missingness audit before dropping anything.
    missing_rates = df.isna().mean().sort_values(ascending=False)
    missing_nonzero = missing_rates[missing_rates > 0]
    dropped_high_missing = missing_rates[missing_rates > 0.50].index.tolist()

    # Exclude expired / hospice transfer encounters.
    df = df[~df["discharge_disposition_id"].isin(EXCLUDED_DISCHARGE_IDS)].copy()
    after_discharge_filter_rows = len(df)

    # Build binary target: 1 = readmitted <30 days, 0 = >30 or NO.
    df["target"] = (df["readmitted"] == "<30").astype(np.int64)

    # Drop >50% missing columns (keeps A1Cresult and max_glu_serum).
    df = df.drop(columns=dropped_high_missing)

    # Map ICD-9 diagnosis codes to 9 clinical categories (+ 'Missing').
    for col in DIAG_COLS:
        if col in df.columns:
            df[col] = df[col].apply(map_icd9_to_group)

    # Convert numerical columns to numeric dtype.
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill remaining categorical NaNs with explicit indicator category.
    cat_cols = [
        c for c in df.columns if c not in ID_COLS + ["readmitted", "target"] + NUMERIC_COLS
    ]
    for col in cat_cols:
        df[col] = df[col].fillna("Missing").astype(str)

    stats = {
        "raw_rows": raw_rows,
        "raw_unique_patients": int(raw_patients),
        "rows_after_hospice_death_filter": after_discharge_filter_rows,
        "excluded_encounters": raw_rows - after_discharge_filter_rows,
        "unique_patients_final": int(df["patient_nbr"].nunique()),
        "positive_rate_overall": float(df["target"].mean()),
        "positive_count_overall": int(df["target"].sum()),
        "missingness_pct_nonzero": {k: round(float(v * 100), 2) for k, v in missing_nonzero.items()},
        "dropped_cols_gt_50pct_missing": dropped_high_missing,
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": cat_cols,
    }
    return df, stats


def prepare_data(csv_path: Path = DATA_PATH, seed: int = SEED) -> Dict:
    """Create leakage-free patient-aware stratified 70/15/15 splits and fit transforms on train only."""
    df, stats = load_and_clean(csv_path)

    # Stratify at the patient level: 1 if patient ever had a <30 readmission.
    patient_label = df.groupby("patient_nbr")["target"].max()
    train_pts, temp_pts = train_test_split(
        patient_label.index.to_numpy(),
        test_size=0.30,
        stratify=patient_label.to_numpy(),
        random_state=seed,
    )
    temp_labels = patient_label.loc[temp_pts].to_numpy()
    val_pts, test_pts = train_test_split(
        temp_pts,
        test_size=0.50,
        stratify=temp_labels,
        random_state=seed,
    )

    train_df = df[df["patient_nbr"].isin(train_pts)].copy()
    val_df = df[df["patient_nbr"].isin(val_pts)].copy()
    test_df = df[df["patient_nbr"].isin(test_pts)].copy()

    # Verify strictly zero patient overlap across splits.
    assert set(train_df["patient_nbr"]).isdisjoint(val_df["patient_nbr"]), "Train/Val patient leak!"
    assert set(train_df["patient_nbr"]).isdisjoint(test_df["patient_nbr"]), "Train/Test patient leak!"
    assert set(val_df["patient_nbr"]).isdisjoint(test_df["patient_nbr"]), "Val/Test patient leak!"

    feature_cols = stats["numeric_cols"] + stats["categorical_cols"]
    X_train_raw, y_train = train_df[feature_cols], train_df["target"].to_numpy()
    X_val_raw, y_val = val_df[feature_cols], val_df["target"].to_numpy()
    X_test_raw, y_test = test_df[feature_cols], test_df["target"].to_numpy()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                stats["numeric_cols"],
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                stats["categorical_cols"],
            ),
        ],
        remainder="drop",
    )

    # Fit strictly on training fold only.
    X_train = np.asarray(preprocessor.fit_transform(X_train_raw), dtype=np.float32)
    X_val = np.asarray(preprocessor.transform(X_val_raw), dtype=np.float32)
    X_test = np.asarray(preprocessor.transform(X_test_raw), dtype=np.float32)

    feature_names = preprocessor.get_feature_names_out().tolist()

    stats["n_features_after_ohe"] = int(X_train.shape[1])
    stats["splits"] = {
        "train": {
            "rows": int(len(y_train)),
            "patients": int(len(train_pts)),
            "pos_count": int(y_train.sum()),
            "pos_rate": round(float(y_train.mean()), 4),
        },
        "val": {
            "rows": int(len(y_val)),
            "patients": int(len(val_pts)),
            "pos_count": int(y_val.sum()),
            "pos_rate": round(float(y_val.mean()), 4),
        },
        "test": {
            "rows": int(len(y_test)),
            "patients": int(len(test_pts)),
            "pos_count": int(y_test.sum()),
            "pos_rate": round(float(y_test.mean()), 4),
        },
    }

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": feature_names,
        "stats": stats,
    }


if __name__ == "__main__":
    import json

    print(f"diabetic_data.csv exists: {DATA_PATH.is_file()} ({DATA_PATH})")
    print(f"IDS_mapping.csv exists:   {IDS_MAPPING_PATH.is_file()} ({IDS_MAPPING_PATH})")

    bundle = prepare_data()
    print("=== DATASET AUDIT (LEAKAGE-FREE 70/15/15 PATIENT SPLIT) ===")
    s = bundle["stats"]
    print(f"Raw rows: {s['raw_rows']:,} | Unique patients: {s['raw_unique_patients']:,}")
    print(
        f"After excluding expired/hospice: {s['rows_after_hospice_death_filter']:,} "
        f"(dropped {s['excluded_encounters']:,}) | Unique patients: {s['unique_patients_final']:,}"
    )
    print(
        f"Overall <30 readmission rate: {s['positive_rate_overall'] * 100:.2f}% "
        f"({s['positive_count_overall']:,} positive encounters)"
    )
    print(f"Missingness (>0%): {s['missingness_pct_nonzero']}")
    print(f"Dropped (>50% missing): {s['dropped_cols_gt_50pct_missing']}")
    print(f"Encoded feature count: {s['n_features_after_ohe']}")
    print(f"Splits: {json.dumps(s['splits'], indent=2)}")
    print("Zero patient_nbr overlap verified across train / val / test.")