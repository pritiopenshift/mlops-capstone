"""
data_prep.py — Stage 2: data cleaning, feature engineering, leakage-safe
preprocessing and splitting for the Hospital Readmission pipeline.

Implement the functions below; they are imported by Data_Preparation.ipynb and by
src/train.py. Expected end state: a model frame of ~69,973 rows at ~9% positive, and a
stratified train/val/test split with the preprocessor fit on the TRAIN split only.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split

import config as cfg

ID_CODE_COLS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]


def load_raw():
    """TODO: read cfg.RAW_CSV with na_values=['?'] so '?' becomes NaN; return the DataFrame."""
    return pd.read_csv(cfg.RAW_CSV, na_values=["?"])
    #raise NotImplementedError


def clean(df):
    """TODO (Stage 2.1): keep the FIRST encounter per patient (drop_duplicates('patient_nbr'))
    to prevent patient-level leakage; drop expired/hospice discharges
    (discharge_disposition_id in cfg.EXPIRED_HOSPICE_DISPOSITIONS); build the binary target
    cfg.TARGET = 1 if readmitted == '<30' else 0; drop the cfg.DROP_COLS that are present.
    Return the cleaned frame (~69,973 rows, ~9% positive)."""
    data = df.copy()

    # Treat ? as missing values
    data = data.replace("?", np.nan)

    # Create the target before removing the original readmitted column
    data[cfg.TARGET] = (data["readmitted"] == "<30").astype(int)

    # Keep only the first hospital encounter for each patient
    data = data.drop_duplicates(
        subset="patient_nbr",
        keep="first"
    )

    # Remove records where the patient could not have a future readmission
    data = data[
        ~data["discharge_disposition_id"].isin(
            cfg.EXPIRED_HOSPICE_DISPOSITIONS
        )
    ].copy()

    # Remove columns that are not useful for modelling
    data = data.drop(
        columns=cfg.DROP_COLS,
        errors="ignore"
    )

    # The original three-class target is no longer required
    data = data.drop(columns=["readmitted"], errors="ignore")

    return data
    #raise NotImplementedError


def engineer_features(df):
    """TODO (Stage 2.2): group ICD9 diag_1/2/3 into clinical categories; map the age band to a
    numeric midpoint; service_utilization = number_outpatient + number_emergency + number_inpatient;
    num_med_changes = count of 'Up'/'Down' across cfg.MED_COLS; collapse high-cardinality
    medical_specialty to top-k + 'Other'. Return the engineered frame."""
    data = df.copy()

    # -------------------------
    # 1. Group ICD-9 diagnoses
    # -------------------------
    def diagnosis_group(value):
        if pd.isna(value):
            return "other"

        try:
            code = float(value)
        except (ValueError, TypeError):
            return "other"

        if 390 <= code <= 459:
            return "circulatory"
        elif 460 <= code <= 519:
            return "respiratory"
        elif 250 <= code < 251:
            return "diabetes"
        elif 800 <= code <= 999:
            return "injury"
        else:
            return "other"

    for col in ["diag_1", "diag_2", "diag_3"]:
        data[f"{col}_group"] = data[col].apply(diagnosis_group)

    # -------------------------
    # 2. Age midpoint
    # -------------------------
    data["age_midpoint"] = (
        data["age"]
        .astype(str)
        .str.extract(r"(\d+)-(\d+)")[ [0, 1] ]
        .astype(float)
        .mean(axis=1)
    )

    # -------------------------
    # 3. Healthcare utilization
    # -------------------------
    utilization_cols = [
        "number_outpatient",
        "number_emergency",
        "number_inpatient"
    ]

    data["service_utilization"] = (
        data[utilization_cols]
        .fillna(0)
        .sum(axis=1)
    )

    # -------------------------
    # 4. Number of medication changes
    # -------------------------
    existing_med_cols = [
        col for col in cfg.MED_COLS
        if col in data.columns
    ]

    data["num_med_changes"] = (
        data[existing_med_cols]
        .isin(["Up", "Down"])
        .sum(axis=1)
    )

    # -------------------------
    # 5. Medical specialty
    # -------------------------
    if "medical_specialty" in data.columns:
        top_specialties = (
            data["medical_specialty"]
            .value_counts(dropna=True)
            .head(10)
            .index
        )

        data["medical_specialty"] = (
            data["medical_specialty"]
            .where(
                data["medical_specialty"].isin(top_specialties),
                "Other"
            )
            .fillna("Other")
        )

    data = data.drop(
        columns=["diag_1", "diag_2", "diag_3", "age"],
        errors="ignore"
    )


    return data
    #raise NotImplementedError


def get_feature_lists(df):
    """TODO: return (numeric_cols, categorical_cols), excluding cfg.TARGET."""
    numeric_cols = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_cols = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    # Target is never an input feature
    if cfg.TARGET in numeric_cols:
        numeric_cols.remove(cfg.TARGET)

    if cfg.TARGET in categorical_cols:
        categorical_cols.remove(cfg.TARGET)

    # Treat coded IDs as categories, not continuous numbers
    for col in ID_CODE_COLS:
        if col in numeric_cols:
            numeric_cols.remove(col)
            categorical_cols.append(col)

    return numeric_cols, categorical_cols
    #raise NotImplementedError


def build_preprocessor(numeric, categorical):
    """TODO (Stage 2.3): return ONE ColumnTransformer — numeric: median SimpleImputer + StandardScaler;
    categorical: constant SimpleImputer + OneHotEncoder(handle_unknown='ignore'). Do NOT fit it here
    (it is fit on the TRAIN split only)."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="Missing"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical)
    ])

    return preprocessor
    #raise NotImplementedError


def get_model_frame():
    """TODO: return engineer_features(clean(load_raw()))."""
    raw = load_raw()
    cleaned = clean(raw)
    model_frame = engineer_features(cleaned)

    return model_frame
    #raise NotImplementedError


def get_splits(df=None):
    """TODO (Stage 2.4): create a STRATIFIED train/val/test split using cfg.RANDOM_STATE,
    cfg.TEST_SIZE and cfg.VAL_SIZE (val taken from the train split). Return
    X_train, X_val, X_test, y_train, y_val, y_test. The class ratio must be preserved across splits;
    the preprocessor is fit on TRAIN only (in the notebook / train.py), never on the full data."""

    if df is None:
        df = get_model_frame()

    X = df.drop(columns=[cfg.TARGET])
    y = df[cfg.TARGET]

    # First separate the test set
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=cfg.TEST_SIZE,
        random_state=cfg.RANDOM_STATE,
        stratify=y
    )

    # Split the remaining data into train and validation
    val_fraction = cfg.VAL_SIZE

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_fraction,
        random_state=cfg.RANDOM_STATE,
        stratify=y_train_val
    )

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    )
    #raise NotImplementedError
