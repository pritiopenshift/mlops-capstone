"""
train.py — Stage 3 + Stage 4.5 support

Run:
    python -m src.train

This module can:
1. Train Logistic Regression and XGBoost
2. Select the best candidate using validation ROC-AUC
3. Evaluate the selected candidate on the test set
4. Log experiments to MLflow
5. Register the candidate as a new MLflow model version
6. Optionally promote the candidate to the production alias

Important:
During automated retraining, promote=False is used.
The candidate is compared with the current production model first.
"""

import json
import shutil

import joblib
import mlflow
import mlflow.sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import config as cfg

from src import data_prep as dp
from src.evaluate import compute_metrics


# ============================================================
# Artifact paths
# ============================================================

ARTIFACT_DIR = cfg.ARTIFACT_DIR

PRODUCTION_MODEL_PATH = ARTIFACT_DIR / "best_model.pkl"
PRODUCTION_METRICS_PATH = ARTIFACT_DIR / "metrics.json"
PRODUCTION_INPUT_COLUMNS_PATH = ARTIFACT_DIR / "input_columns.json"
PRODUCTION_REFERENCE_PATH = ARTIFACT_DIR / "reference_sample.csv"

CANDIDATE_MODEL_PATH = ARTIFACT_DIR / "candidate_model.pkl"
CANDIDATE_METRICS_PATH = ARTIFACT_DIR / "candidate_metrics.json"
CANDIDATE_INPUT_COLUMNS_PATH = ARTIFACT_DIR / "candidate_input_columns.json"
CANDIDATE_REFERENCE_PATH = ARTIFACT_DIR / "candidate_reference_sample.csv"


# ============================================================
# MLflow setup
# ============================================================

def setup_mlflow():

    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(cfg.MLFLOW_EXPERIMENT)

    print("MLflow tracking URI:", mlflow.get_tracking_uri())
    print("MLflow experiment:", cfg.MLFLOW_EXPERIMENT)


# ============================================================
# Build Logistic Regression pipeline
# ============================================================

def build_logreg_pipeline(numeric_cols, categorical_cols):

    preprocessor = dp.build_preprocessor(
        numeric_cols,
        categorical_cols
    )

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=cfg.RANDOM_STATE
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])


# ============================================================
# Build XGBoost pipeline
# ============================================================

def build_xgb_pipeline(
    numeric_cols,
    categorical_cols,
    scale_pos_weight
):

    preprocessor = dp.build_preprocessor(
        numeric_cols,
        categorical_cols
    )

    model = XGBClassifier(
        **cfg.XGB_PARAMS,
        scale_pos_weight=scale_pos_weight
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])


# ============================================================
# Log one model
# ============================================================

def log_model_run(
    run_name,
    model_name,
    pipeline,
    params,
    metrics,
    artifact_name
):

    with mlflow.start_run(run_name=run_name):

        safe_params = {
            key: str(value)
            for key, value in params.items()
        }

        mlflow.log_params(safe_params)
        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name=artifact_name
        )

        run_id = mlflow.active_run().info.run_id

    print(f"{model_name} MLflow run: {run_id}")

    return run_id


# ============================================================
# Register model version
# ============================================================

def register_candidate(
    run_id,
    artifact_path,
    model_name,
    validation_metrics,
    test_metrics
):

    model_uri = f"runs:/{run_id}/{artifact_path}"

    print("\nRegistering candidate model in MLflow...")

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=cfg.REGISTERED_MODEL
    )

    version = str(registered_model.version)

    print("Registered model:", cfg.REGISTERED_MODEL)
    print("Candidate version:", version)

    client = mlflow.tracking.MlflowClient()

    # Store useful metadata on the version
    client.set_model_version_tag(
        cfg.REGISTERED_MODEL,
        version,
        "model_name",
        str(model_name)
    )

    client.set_model_version_tag(
        cfg.REGISTERED_MODEL,
        version,
        "validation_roc_auc",
        str(validation_metrics["roc_auc"])
    )

    client.set_model_version_tag(
        cfg.REGISTERED_MODEL,
        version,
        "test_roc_auc",
        str(test_metrics["roc_auc"])
    )

    client.set_model_version_tag(
        cfg.REGISTERED_MODEL,
        version,
        "test_recall",
        str(test_metrics["recall"])
    )

    client.set_model_version_tag(
        cfg.REGISTERED_MODEL,
        version,
        "candidate_status",
        "registered"
    )

    return version


# ============================================================
# Promote registered model
# ============================================================

def promote_model_version(version):

    client = mlflow.tracking.MlflowClient()

    client.set_registered_model_alias(
        name=cfg.REGISTERED_MODEL,
        alias="production",
        version=str(version)
    )

    client.set_model_version_tag(
        cfg.REGISTERED_MODEL,
        str(version),
        "candidate_status",
        "promoted"
    )

    print(
        f"Model version {version} promoted "
        f"to 'production' alias."
    )


# ============================================================
# Save candidate artifacts
# ============================================================

def save_candidate_artifacts(
    model,
    model_name,
    validation_metrics,
    test_metrics,
    X_train,
    y_train
):

    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        CANDIDATE_MODEL_PATH
    )

    metrics = {
        "best_model": model_name,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "selection_metric": "roc_auc"
    }

    with open(
        CANDIDATE_METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=2
        )

    input_columns = X_train.columns.tolist()

    with open(
        CANDIDATE_INPUT_COLUMNS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            input_columns,
            file,
            indent=2
        )

    reference_sample = X_train.copy()
    reference_sample[cfg.TARGET] = y_train.values

    reference_sample.to_csv(
        CANDIDATE_REFERENCE_PATH,
        index=False
    )

    print("\nCandidate artifacts saved:")
    print("-", CANDIDATE_MODEL_PATH)
    print("-", CANDIDATE_METRICS_PATH)
    print("-", CANDIDATE_INPUT_COLUMNS_PATH)
    print("-", CANDIDATE_REFERENCE_PATH)


# ============================================================
# Publish candidate as production artifacts
# ============================================================

def publish_candidate_artifacts():

    required_files = [
        CANDIDATE_MODEL_PATH,
        CANDIDATE_METRICS_PATH,
        CANDIDATE_INPUT_COLUMNS_PATH,
        CANDIDATE_REFERENCE_PATH
    ]

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(
                f"Candidate artifact not found: {path}"
            )

    shutil.copy2(
        CANDIDATE_MODEL_PATH,
        PRODUCTION_MODEL_PATH
    )

    shutil.copy2(
        CANDIDATE_METRICS_PATH,
        PRODUCTION_METRICS_PATH
    )

    shutil.copy2(
        CANDIDATE_INPUT_COLUMNS_PATH,
        PRODUCTION_INPUT_COLUMNS_PATH
    )

    shutil.copy2(
        CANDIDATE_REFERENCE_PATH,
        PRODUCTION_REFERENCE_PATH
    )

    print("\nCandidate artifacts published as production artifacts.")


# ============================================================
# Main training function
# ============================================================

def train_and_log(promote=False):
    """TODO (Stage 3):
    - Get splits + feature lists from src.data_prep; compute scale_pos_weight = neg / pos.
    - Build two FULL sklearn Pipelines (preprocessor + classifier):
        * LogisticRegression(class_weight='balanced')           (baseline)
        * XGBClassifier(scale_pos_weight=..., **cfg.XGB_PARAMS)  (advanced)
    - For each model: fit on train, evaluate on validation (src.evaluate.compute_metrics),
      and log params + metrics + the model to the MLflow experiment cfg.MLFLOW_EXPERIMENT.
    - Pick the best by validation ROC-AUC, evaluate on the test split, then register it
      (cfg.REGISTERED_MODEL) and promote to the 'production' alias.
    - Save artifacts: best_model.pkl, metrics.json, reference_sample.csv, input_columns.json.
    Return (best_model_name, test_metrics). Expected validation ROC-AUC ~0.65."""
    #raise NotImplementedErroromplete training and candidate information.

    print("=" * 60)
    print("STARTING MODEL TRAINING")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. MLflow setup
    # --------------------------------------------------------

    setup_mlflow()

    # --------------------------------------------------------
    # 2. Prepare data
    # --------------------------------------------------------

    print("\nPreparing data...")

    model_df = dp.get_model_frame()

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = dp.get_splits(model_df)

    numeric_cols, categorical_cols = dp.get_feature_lists(
        X_train
    )

    print("Train rows:", len(X_train))
    print("Validation rows:", len(X_val))
    print("Test rows:", len(X_test))
    print(
        "Positive rate (train):",
        round(y_train.mean(), 4)
    )

    # --------------------------------------------------------
    # 3. Logistic Regression
    # --------------------------------------------------------

    print("\nTraining Logistic Regression...")

    logreg_pipeline = build_logreg_pipeline(
        numeric_cols,
        categorical_cols
    )

    logreg_pipeline.fit(
        X_train,
        y_train
    )

    logreg_val_prob = (
        logreg_pipeline.predict_proba(X_val)[:, 1]
    )

    logreg_metrics = compute_metrics(
        y_val,
        logreg_val_prob
    )

    print(
        "Logistic Regression validation metrics:"
    )

    print(logreg_metrics)

    logreg_run_id = log_model_run(
        run_name="logistic_regression_baseline",
        model_name="Logistic Regression",
        pipeline=logreg_pipeline,
        params={
            "model": "LogisticRegression",
            "class_weight": "balanced",
            "max_iter": 1000,
            "random_state": cfg.RANDOM_STATE
        },
        metrics=logreg_metrics,
        artifact_name="logistic_regression_model"
    )

    # --------------------------------------------------------
    # 4. XGBoost
    # --------------------------------------------------------

    print("\nTraining XGBoost...")

    negative = int(
        (y_train == 0).sum()
    )

    positive = int(
        (y_train == 1).sum()
    )

    if positive == 0:

        raise ValueError(
            "Training data contains no positive samples."
        )

    scale_pos_weight = negative / positive

    print("Negative samples:", negative)
    print("Positive samples:", positive)
    print(
        "scale_pos_weight:",
        round(scale_pos_weight, 4)
    )

    xgb_pipeline = build_xgb_pipeline(
        numeric_cols,
        categorical_cols,
        scale_pos_weight
    )

    xgb_pipeline.fit(
        X_train,
        y_train
    )

    xgb_val_prob = (
        xgb_pipeline.predict_proba(X_val)[:, 1]
    )

    xgb_metrics = compute_metrics(
        y_val,
        xgb_val_prob
    )

    print(
        "XGBoost validation metrics:"
    )

    print(xgb_metrics)

    xgb_params = {
        "model": "XGBoost",
        "scale_pos_weight": scale_pos_weight,
        "random_state": cfg.RANDOM_STATE,
        **cfg.XGB_PARAMS
    }

    xgb_run_id = log_model_run(
        run_name="xgboost_advanced",
        model_name="XGBoost",
        pipeline=xgb_pipeline,
        params=xgb_params,
        metrics=xgb_metrics,
        artifact_name="xgboost_model"
    )

    # --------------------------------------------------------
    # 5. Select best candidate
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("SELECTING BEST CANDIDATE")
    print("=" * 60)

    if (
        xgb_metrics["roc_auc"]
        > logreg_metrics["roc_auc"]
    ):

        best_model = xgb_pipeline
        best_model_name = "XGBoost"
        best_validation_metrics = xgb_metrics
        best_run_id = xgb_run_id
        model_artifact_path = "xgboost_model"

    else:

        best_model = logreg_pipeline
        best_model_name = "Logistic Regression"
        best_validation_metrics = logreg_metrics
        best_run_id = logreg_run_id
        model_artifact_path = "logistic_regression_model"

    print("Best candidate:", best_model_name)

    print(
        "Best validation ROC-AUC:",
        best_validation_metrics["roc_auc"]
    )

    # --------------------------------------------------------
    # 6. Evaluate candidate on test set
    # --------------------------------------------------------

    print("\nEvaluating candidate on test set...")

    test_prob = (
        best_model.predict_proba(X_test)[:, 1]
    )

    test_metrics = compute_metrics(
        y_test,
        test_prob
    )

    print("Candidate test metrics:")
    print(test_metrics)

    # --------------------------------------------------------
    # 7. Save candidate artifacts
    # --------------------------------------------------------

    save_candidate_artifacts(
        model=best_model,
        model_name=best_model_name,
        validation_metrics=best_validation_metrics,
        test_metrics=test_metrics,
        X_train=X_train,
        y_train=y_train
    )

    # --------------------------------------------------------
    # 8. Register candidate
    # --------------------------------------------------------

    candidate_version = register_candidate(
        run_id=best_run_id,
        artifact_path=model_artifact_path,
        model_name=best_model_name,
        validation_metrics=best_validation_metrics,
        test_metrics=test_metrics
    )

    # --------------------------------------------------------
    # 9. Optional direct promotion
    # --------------------------------------------------------

    promoted = False

    if promote:

        print(
            "\nDirect promotion requested."
        )

        promote_model_version(
            candidate_version
        )

        publish_candidate_artifacts()

        promoted = True

    else:

        print(
            "\nCandidate registered but NOT promoted."
        )

        print(
            "Candidate-versus-production comparison "
            "must be performed before promotion."
        )

    # --------------------------------------------------------
    # 10. Return structured result
    # --------------------------------------------------------

    result = {
        "best_model": best_model_name,
        "validation_metrics": best_validation_metrics,
        "test_metrics": test_metrics,
        "candidate_run_id": best_run_id,
        "candidate_model_version": str(candidate_version),
        "promoted": promoted,
        "selection_metric": "roc_auc"
    }

    return result


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    result = train_and_log(
        promote=True
    )
    print("\nTraining completed successfully.")
    print(
        json.dumps(
            result,
            indent=2
        )
    )

