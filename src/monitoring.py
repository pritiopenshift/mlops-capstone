"""
monitoring.py — Stage 4.4: data + prediction drift monitoring.
Compares a production 'current' batch against the saved training reference.

Run:  python -m src.monitoring
"""
import config as cfg
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from evidently import Report
from evidently.presets import DataDriftPreset

DRIFT_THRESHOLD = 0.20

REFERENCE_DATA_PATH = Path(cfg.ARTIFACT_DIR) / "reference_sample.csv"
CURRENT_DATA_PATH = Path(cfg.ARTIFACT_DIR) / "current_batch.csv"

MODEL_PATH = Path(cfg.ARTIFACT_DIR) / "best_model.pkl"
INPUT_COLUMNS_PATH = Path(cfg.ARTIFACT_DIR) / "input_columns.json"

DRIFT_REPORT_PATH = Path(cfg.ARTIFACT_DIR) / "drift_report.html"
SUMMARY_PATH = Path(cfg.ARTIFACT_DIR) / "drift_summary.json"

def run_monitoring():
    """TODO (Stage 4.4):
    - Load artifacts/reference_sample.csv (training baseline) and artifacts/current_batch.csv.
    - Feature drift: run Evidently DataDriftPreset(reference vs current) and save drift_report.html;
      read number_of_drifted_columns / number_of_columns / dataset_drift.
    - Prediction drift: load artifacts/best_model.pkl and compute the PSI between the reference and
      current predicted probabilities.
    - Write artifacts/drift_summary.json and return the summary dict.
      Expected (reference run): ~6/39 features drifted, dataset_drift False, prediction PSI ~0.46."""
    print("=" * 60)
    print("STARTING MODEL MONITORING")
    print("=" * 60)

    # --------------------------------------------------
    # 1. Load reference and current data
    # --------------------------------------------------

    print(f"\nReference path: {REFERENCE_DATA_PATH}")
    print(f"Current path: {CURRENT_DATA_PATH}")

    reference_df = pd.read_csv(REFERENCE_DATA_PATH)
    current_df = pd.read_csv(CURRENT_DATA_PATH)

    print(f"Reference shape: {reference_df.shape}")
    print(f"Current shape: {current_df.shape}")

    # Use only columns common to both datasets
    common_columns = sorted(
        set(reference_df.columns).intersection(current_df.columns)
    )

    reference_data = reference_df[common_columns].copy()
    current_data = current_df[common_columns].copy()

    print(f"Common columns monitored: {len(common_columns)}")

    # --------------------------------------------------
    # 2. Feature drift using Evidently
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("FEATURE DRIFT MONITORING - EVIDENTLY")
    print("=" * 60)

    # report = Report(
    #     metrics=[
    #         DataDriftPreset()
    #     ]
    # )

    # report.run(
    #     reference_data=reference_data,
    #     current_data=current_data
    # )

    # report.save_html(DRIFT_REPORT_PATH)

    report = Report(
      metrics=[DataDriftPreset()]
    )

    snapshot = report.run(reference_data=reference_data,
                          current_data=current_data
              )

    snapshot.save_html(str(DRIFT_REPORT_PATH))

    print(f"HTML drift report saved to: {DRIFT_REPORT_PATH}")

    # # Get Evidently results
    # report_dict = report.as_dict()

    # Get Evidently results
    report_dict = snapshot.dict()

    print("\nEvidently feature drift report generated successfully.")

    # --------------------------------------------------
    # 3. Prediction drift
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("PREDICTION DRIFT MONITORING")
    print("=" * 60)

    model = joblib.load(MODEL_PATH)

    with open(INPUT_COLUMNS_PATH, "r") as f:
        input_columns = json.load(f)

    # Ensure correct feature columns and order
    reference_X = reference_df.reindex(
        columns=input_columns,
        fill_value=0
    )

    current_X = current_df.reindex(
        columns=input_columns,
        fill_value=0
    )

    # Generate predicted probabilities
    reference_predictions = model.predict_proba(
        reference_X
    )[:, 1]

    current_predictions = model.predict_proba(
        current_X
    )[:, 1]

    prediction_psi = calculate_psi(
        reference_predictions,
        current_predictions
    )

    prediction_drift = prediction_psi >= DRIFT_THRESHOLD

    print(
        f"Reference prediction mean: "
        f"{np.mean(reference_predictions):.4f}"
    )

    print(
        f"Current prediction mean: "
        f"{np.mean(current_predictions):.4f}"
    )

    print(f"Prediction PSI: {prediction_psi:.4f}")

    print(
        f"Prediction drift: "
        f"{'YES' if prediction_drift else 'NO'}"
    )

    # --------------------------------------------------
    # 4. Create summary
    # --------------------------------------------------

    summary = {
        "feature_drift": report_dict,
        "prediction_psi": round(float(prediction_psi), 4),
        "prediction_drift_detected": bool(prediction_drift),
        "reference_prediction_mean": round(
            float(np.mean(reference_predictions)), 4
        ),
        "current_prediction_mean": round(
            float(np.mean(current_predictions)), 4
        )
    }

    # --------------------------------------------------
    # 5. Save summary
    # --------------------------------------------------

    with open(SUMMARY_PATH, "w") as f:
        json.dump(
            summary,
            f,
            indent=4,
            default=str
        )

    print("\n" + "=" * 60)
    print("MONITORING COMPLETED")
    print("=" * 60)

    print(f"Drift summary saved to: {SUMMARY_PATH}")
    print(f"Drift HTML report saved to: {DRIFT_REPORT_PATH}")

    return summary

# def run_monitoring():
#     """TODO (Stage 4.4):
#     - Load artifacts/reference_sample.csv (training baseline) and artifacts/current_batch.csv.
#     - Feature drift: run Evidently DataDriftPreset(reference vs current) and save drift_report.html;
#       read number_of_drifted_columns / number_of_columns / dataset_drift.
#     - Prediction drift: load artifacts/best_model.pkl and compute the PSI between the reference and
#       current predicted probabilities.
#     - Write artifacts/drift_summary.json and return the summary dict.
#     Expected (reference run): ~6/39 features drifted, dataset_drift False, prediction PSI ~0.46."""
#     #raise NotImplementedError
#     print("Starting monitoring...")

#     print(f"Reference path: {REFERENCE_DATA_PATH}")
#     print(f"Current path: {CURRENT_DATA_PATH}")

#     reference_df = pd.read_csv(REFERENCE_DATA_PATH)
#     current_df = pd.read_csv(CURRENT_DATA_PATH)

#     print(f"Reference shape: {reference_df.shape}")
#     print(f"Current shape: {current_df.shape}")

#     # Find columns available in both datasets
#     common_columns = sorted(
#         set(reference_df.columns).intersection(current_df.columns)
#     )

#     print(f"\nCommon columns to monitor: {len(common_columns)}")

#     feature_results = []

#     for column in common_columns:
#         reference = reference_df[column]
#         current = current_df[column]

#         psi = calculate_psi(reference, current)

#         drifted = psi >= DRIFT_THRESHOLD

#         feature_results.append({
#             "feature": column,
#             "psi": round(float(psi), 4),
#             "drift_detected": bool(drifted),
#         })

#         print(
#             f"{column}: PSI={psi:.4f}, "
#             f"drift={'YES' if drifted else 'NO'}"
#         )


def calculate_psi(reference, current, bins=10):
      reference = pd.Series(reference).dropna()
      current = pd.Series(current).dropna()

      # Skip empty columns
      if len(reference) == 0 or len(current) == 0:
          return 0.0

      # --------------------------------------------------
      # Numeric columns
      # --------------------------------------------------

      if pd.api.types.is_numeric_dtype(reference):

          try:
              breakpoints = np.percentile(
                  reference,
                  np.linspace(0, 100, bins + 1)
              )

              breakpoints = np.unique(breakpoints)

              # Constant or nearly constant column
              if len(breakpoints) < 2:
                  return 0.0

              reference_counts, _ = np.histogram(
                  reference,
                  bins=breakpoints
              )

              current_counts, _ = np.histogram(
                  current,
                  bins=breakpoints
              )

          except Exception as error:
              print(f"Warning calculating PSI: {error}")
              return 0.0

      # --------------------------------------------------
      # Categorical columns
      # --------------------------------------------------

      else:

          categories = (
              set(reference.astype(str).unique())
              | set(current.astype(str).unique())
          )

          reference_counts = (
              reference.astype(str)
              .value_counts()
              .reindex(list(categories), fill_value=0)
              .values
          )

          current_counts = (
              current.astype(str)
              .value_counts()
              .reindex(list(categories), fill_value=0)
              .values
          )

      # --------------------------------------------------
      # Convert counts to proportions
      # --------------------------------------------------

      reference_pct = (
          reference_counts / max(reference_counts.sum(), 1)
      )

      current_pct = (
          current_counts / max(current_counts.sum(), 1)
      )

      # Avoid division by zero and log(0)
      reference_pct = np.where(
          reference_pct == 0,
          0.0001,
          reference_pct
      )

      current_pct = np.where(
          current_pct == 0,
          0.0001,
          current_pct
      )

      # PSI formula
      psi = np.sum(
          (current_pct - reference_pct)
          * np.log(current_pct / reference_pct)
      )

      return float(psi)


# --------------------------------------------------
# Monitor drift
# --------------------------------------------------

def monitor_drift(reference_df, current_df):

    common_columns = [
        column
        for column in reference_df.columns
        if column in current_df.columns
        and column != cfg.TARGET
    ]

    column_results = {}

    for column in common_columns:

        psi = calculate_psi(
            reference_df[column],
            current_df[column]
        )

        column_results[column] = {
            "psi": round(psi, 4),
            "drift_detected": psi > DRIFT_THRESHOLD
        }

    drifted_columns = [
        column
        for column, result in column_results.items()
        if result["drift_detected"]
    ]

    report = {
        "drift_threshold": DRIFT_THRESHOLD,
        "total_columns_checked": len(common_columns),
        "drifted_columns_count": len(drifted_columns),
        "drift_detected": len(drifted_columns) > 0,
        "drifted_columns": drifted_columns,
        "column_results": column_results
    }

    return report


# --------------------------------------------------
# Save monitoring report
# --------------------------------------------------

def save_report(report):

    Path(cfg.ARTIFACT_DIR).mkdir(
        parents=True,
        exist_ok=True
    )

    with open(DRIFT_REPORT_PATH, "w") as file:
        json.dump(
            report,
            file,
            indent=4
        )

    print(f"\nDrift report saved to: {DRIFT_REPORT_PATH}")

def monitor_prediction_drift(reference_df, current_df):
    print("\n" + "=" * 60)
    print("PREDICTION DRIFT MONITORING")
    print("=" * 60)

    model = joblib.load(MODEL_PATH)

    # Use only features expected by the model
    with open(Path(cfg.ARTIFACT_DIR) / "input_columns.json", "r") as f:
        input_columns = json.load(f)

    reference_X = reference_df.reindex(
        columns=input_columns,
        fill_value=0
    )

    current_X = current_df.reindex(
        columns=input_columns,
        fill_value=0
    )

    # Generate probability predictions
    reference_predictions = model.predict_proba(reference_X)[:, 1]
    current_predictions = model.predict_proba(current_X)[:, 1]

    # Compare prediction distributions using PSI
    prediction_psi = calculate_psi(
        reference_predictions,
        current_predictions
    )

    prediction_drift = prediction_psi >= DRIFT_THRESHOLD

    print(f"Reference predictions: {len(reference_predictions)}")
    print(f"Current predictions: {len(current_predictions)}")
    print(f"Prediction PSI: {prediction_psi:.4f}")
    print(
        f"Prediction drift detected: "
        f"{'YES' if prediction_drift else 'NO'}"
    )

    return {
        "prediction_psi": round(float(prediction_psi), 4),
        "prediction_drift_detected": bool(prediction_drift),
        "reference_prediction_mean": round(
            float(np.mean(reference_predictions)), 4
        ),
        "current_prediction_mean": round(
            float(np.mean(current_predictions)), 4
        )
    }


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("=" * 60)
    print("HOSPITAL READMISSION - DRIFT MONITORING")
    print("=" * 60)

    # Check files exist
    if not REFERENCE_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Reference file not found: {REFERENCE_DATA_PATH}"
        )

    if not CURRENT_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Current batch file not found: {CURRENT_DATA_PATH}"
        )

    print("\nLoading reference data...")
    reference_df = pd.read_csv(REFERENCE_DATA_PATH)

    print("Loading current data...")
    current_df = pd.read_csv(CURRENT_DATA_PATH)

    print(f"\nReference data shape: {reference_df.shape}")
    print(f"Current data shape:   {current_df.shape}")

    print("\nChecking for data drift...")

    report = monitor_drift(
        reference_df,
        current_df
    )

    print("\nMonitoring Summary")
    print("-" * 40)

    print(
        f"Columns checked: "
        f"{report['total_columns_checked']}"
    )

    print(
        f"Drifted columns: "
        f"{report['drifted_columns_count']}"
    )

    print(
        f"Overall drift detected: "
        f"{report['drift_detected']}"
    )

    if report["drifted_columns"]:
        print("\nDrifted columns:")
        for column in report["drifted_columns"]:
            psi = report["column_results"][column]["psi"]
            print(
                f"  - {column}: PSI = {psi}"
            )
    else:
        print("\nNo significant drift detected.")

    save_report(report)

    return report


if __name__ == "__main__":
    run_monitoring()
