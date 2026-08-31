"""
retrain.py — Stage 4.5

Run:
    python -m src.retrain

Workflow:
1. Read monitoring summary
2. Evaluate multi-signal retraining triggers
3. If triggered, train a new candidate
4. Compare candidate against production
5. Promote only if candidate meets promotion criteria
6. Keep current production model otherwise
7. Save complete decision record
"""

import json
from datetime import datetime
from pathlib import Path

import mlflow
import mlflow.sklearn

import config as cfg

from src import data_prep as dp
from src.evaluate import compute_metrics
from src.train import (
    train_and_log,
    promote_model_version,
    publish_candidate_artifacts
)


# ============================================================
# Paths
# ============================================================

DRIFT_SUMMARY_PATH = (
    Path(cfg.ARTIFACT_DIR)
    / "drift_summary.json"
)

DECISION_PATH = (
    Path(cfg.ARTIFACT_DIR)
    / "retraining_decision.json"
)


# ============================================================
# Thresholds
# ============================================================

PSI_THRESHOLD = 0.20

DRIFT_SHARE_THRESHOLD = 0.30


# ============================================================
# Promotion criteria
# ============================================================

SELECTION_METRIC = "roc_auc"

MIN_ROC_AUC_IMPROVEMENT = 0.0

MAX_RECALL_DROP = 0.02


# ============================================================
# Helper: safe bool conversion
# ============================================================

def to_bool(value):

    if isinstance(value, bool):

        return value

    if isinstance(value, str):

        return value.strip().lower() in (
            "true",
            "yes",
            "1"
        )

    return bool(value)


# ============================================================
# Decide whether retraining is required
# ============================================================

def decide(summary):
    """TODO: return a list of human-readable reasons if any trigger fires —
    prediction_psi > PSI_THRESHOLD, share_drifted > DRIFT_SHARE_THRESHOLD, or dataset_drift is True.
    An empty list means no retraining is needed."""
    #raise NotImplementedError
    """
    Return a list of human-readable reasons if any
    retraining trigger fires.

    Triggers:
    1. prediction_psi > PSI_THRESHOLD
    2. share_drifted > DRIFT_SHARE_THRESHOLD
    3. dataset_drift is True

    Empty list means retraining is not required.
    """

    reasons = []

    # --------------------------------------------------------
    # 1. Prediction PSI
    # --------------------------------------------------------

    prediction_psi = summary.get(
        "prediction_psi",
        0.0
    )

    try:

        prediction_psi = float(
            prediction_psi
        )

    except (
        TypeError,
        ValueError
    ):

        prediction_psi = 0.0

    if prediction_psi > PSI_THRESHOLD:

        reasons.append(
            f"Prediction PSI "
            f"{prediction_psi:.4f} "
            f"is greater than threshold "
            f"{PSI_THRESHOLD:.2f}"
        )

    # --------------------------------------------------------
    # 2. Drifted feature share
    # --------------------------------------------------------

    share_drifted = summary.get(
        "share_drifted"
    )

    if share_drifted is None:

        drifted_columns = summary.get(
            "drifted_columns_count",
            summary.get(
                "number_of_drifted_columns",
                0
            )
        )

        total_columns = summary.get(
            "total_columns_checked",
            summary.get(
                "number_of_columns",
                0
            )
        )

        try:

            if float(total_columns) > 0:

                share_drifted = (
                    float(drifted_columns)
                    / float(total_columns)
                )

            else:

                share_drifted = 0.0

        except (
            TypeError,
            ValueError
        ):

            share_drifted = 0.0

    try:

        share_drifted = float(
            share_drifted
        )

    except (
        TypeError,
        ValueError
    ):

        share_drifted = 0.0

    if share_drifted > DRIFT_SHARE_THRESHOLD:

        reasons.append(
            f"Drifted feature share "
            f"{share_drifted:.4f} "
            f"is greater than threshold "
            f"{DRIFT_SHARE_THRESHOLD:.2f}"
        )

    # --------------------------------------------------------
    # 3. Dataset drift
    # --------------------------------------------------------

    dataset_drift = to_bool(
        summary.get(
            "dataset_drift",
            False
        )
    )

    if dataset_drift:

        reasons.append(
            "Evidently detected dataset drift"
        )

    return reasons


# ============================================================
# Load current production model
# ============================================================

def get_production_model_info():

    mlflow.set_tracking_uri(
        cfg.MLFLOW_TRACKING_URI
    )

    client = mlflow.tracking.MlflowClient()

    try:

        production_version = (
            client.get_model_version_by_alias(
                cfg.REGISTERED_MODEL,
                "production"
            )
        )

        version = str(
            production_version.version
        )

        model_uri = (
            f"models:/{cfg.REGISTERED_MODEL}"
            f"@production"
        )

        model = mlflow.sklearn.load_model(
            model_uri
        )

        return {
            "exists": True,
            "version": version,
            "model": model,
            "source": "MLflow production alias"
        }

    except Exception as error:

        print(
            "\nNo production model alias found."
        )

        print(str(error))

        return {
            "exists": False,
            "version": None,
            "model": None,
            "source": None
        }


# ============================================================
# Evaluate production model
# ============================================================

def evaluate_production_model(model):

    model_df = dp.get_model_frame()

    (
        _,
        _,
        X_test,
        _,
        _,
        y_test
    ) = dp.get_splits(
        model_df
    )

    probabilities = (
        model.predict_proba(X_test)[:, 1]
    )

    metrics = compute_metrics(
        y_test,
        probabilities
    )

    return metrics


# ============================================================
# Compare candidate and production
# ============================================================

def compare_models(
    production_metrics,
    candidate_metrics
):

    comparison = {
        "selection_metric": SELECTION_METRIC,
        "production": production_metrics,
        "candidate": candidate_metrics,
        "candidate_better": False,
        "reasons": []
    }

    # --------------------------------------------------------
    # ROC-AUC comparison
    # --------------------------------------------------------

    production_auc = float(
        production_metrics["roc_auc"]
    )

    candidate_auc = float(
        candidate_metrics["roc_auc"]
    )

    auc_difference = (
        candidate_auc
        - production_auc
    )

    comparison[
        "roc_auc_difference"
    ] = round(
        auc_difference,
        6
    )

    if (
        candidate_auc
        >= production_auc
        + MIN_ROC_AUC_IMPROVEMENT
    ):

        comparison["reasons"].append(
            "Candidate meets ROC-AUC "
            "promotion requirement"
        )

        auc_pass = True

    else:

        comparison["reasons"].append(
            "Candidate does not meet "
            "ROC-AUC promotion requirement"
        )

        auc_pass = False

    # --------------------------------------------------------
    # Recall guardrail
    # --------------------------------------------------------

    production_recall = float(
        production_metrics["recall"]
    )

    candidate_recall = float(
        candidate_metrics["recall"]
    )

    recall_difference = (
        candidate_recall
        - production_recall
    )

    comparison[
        "recall_difference"
    ] = round(
        recall_difference,
        6
    )

    if (
        candidate_recall
        >= production_recall
        - MAX_RECALL_DROP
    ):

        comparison["reasons"].append(
            "Candidate meets recall guardrail"
        )

        recall_pass = True

    else:

        comparison["reasons"].append(
            "Candidate fails recall guardrail"
        )

        recall_pass = False

    # --------------------------------------------------------
    # Final decision
    # --------------------------------------------------------

    comparison[
        "candidate_better"
    ] = bool(
        auc_pass
        and recall_pass
    )

    return comparison


# ============================================================
# Save decision
# ============================================================

def save_decision(decision):

    Path(
        cfg.ARTIFACT_DIR
    ).mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        DECISION_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            decision,
            file,
            indent=2,
            default=str
        )

    print(
        "\nDecision record saved to:"
    )

    print(
        DECISION_PATH
    )


# ============================================================
# Main workflow
# ============================================================

def run_retraining_workflow():
    """TODO (Stage 4.5): read artifacts/drift_summary.json; if decide() returns reasons, retrain
    (call src.train.train_and_log, which registers + promotes a new version) and record
    artifacts/retraining_decision.json with the reasons + new metrics. Return the decision dict.
    In production the retrain would use freshly LABELLED data; here it re-runs the pipeline to
    demonstrate the automated workflow + versioning."""
    #raise NotImplementedError
    print("=" * 60)
    print("STARTING RETRAINING WORKFLOW")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. Check monitoring summary
    # --------------------------------------------------------

    print(
        "\nReading monitoring summary from:"
    )

    print(
        DRIFT_SUMMARY_PATH
    )

    if not DRIFT_SUMMARY_PATH.exists():

        raise FileNotFoundError(
            f"Monitoring summary not found: "
            f"{DRIFT_SUMMARY_PATH}"
        )

    with open(
        DRIFT_SUMMARY_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        summary = json.load(
            file
        )

    # --------------------------------------------------------
    # 2. Evaluate triggers
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("EVALUATING RETRAINING TRIGGERS")
    print("=" * 60)

    reasons = decide(
        summary
    )

    retraining_triggered = (
        len(reasons) > 0
    )

    # --------------------------------------------------------
    # Initial decision record
    # --------------------------------------------------------

    decision = {
        "timestamp": (
            datetime.now().isoformat()
        ),
        "retraining_triggered": (
            retraining_triggered
        ),
        "trigger_reasons": reasons,
        "thresholds": {
            "prediction_psi": PSI_THRESHOLD,
            "drift_share": DRIFT_SHARE_THRESHOLD
        },
        "monitoring_summary": summary,
        "production_model": None,
        "candidate_model": None,
        "comparison": None,
        "promotion_decision": None
    }

    # --------------------------------------------------------
    # 3. No trigger
    # --------------------------------------------------------

    if not retraining_triggered:

        print(
            "\nNO RETRAINING REQUIRED"
        )

        print(
            "All monitoring signals are "
            "within thresholds."
        )

        decision[
            "promotion_decision"
        ] = {
            "promoted": False,
            "reason": (
                "Retraining was not triggered"
            )
        }

        save_decision(
            decision
        )

        return decision

    # --------------------------------------------------------
    # 4. Retraining triggered
    # --------------------------------------------------------

    print(
        "\nRETRAINING TRIGGERED"
    )

    print(
        "\nReasons:"
    )

    for index, reason in enumerate(
        reasons,
        start=1
    ):

        print(
            f"{index}. {reason}"
        )

    # --------------------------------------------------------
    # 5. Get current production model
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("LOADING CURRENT PRODUCTION MODEL")
    print("=" * 60)

    production_info = (
        get_production_model_info()
    )

    decision[
        "production_model"
    ] = {
        "exists": production_info["exists"],
        "version": production_info["version"],
        "source": production_info["source"],
        "metrics": None
    }

    # --------------------------------------------------------
    # Evaluate production before training
    # --------------------------------------------------------

    production_metrics = None

    if production_info["exists"]:

        print(
            "\nEvaluating production model..."
        )

        production_metrics = (
            evaluate_production_model(
                production_info["model"]
            )
        )

        decision[
            "production_model"
        ]["metrics"] = (
            production_metrics
        )

        print(
            "Production metrics:"
        )

        print(
            production_metrics
        )

    # --------------------------------------------------------
    # 6. Train candidate WITHOUT promotion
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("TRAINING NEW CANDIDATE")
    print("=" * 60)

    candidate_result = (
        train_and_log(
            promote=False
        )
    )

    decision[
        "candidate_model"
    ] = candidate_result

    candidate_metrics = (
        candidate_result[
            "test_metrics"
        ]
    )

    # --------------------------------------------------------
    # 7. Compare and decide promotion
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print(
        "CANDIDATE VS PRODUCTION COMPARISON"
    )
    print("=" * 60)

    # First model case
    if not production_info["exists"]:

        print(
            "No existing production model."
        )

        print(
            "Promoting candidate as initial production model."
        )

        promote_model_version(
            candidate_result[
                "candidate_model_version"
            ]
        )

        publish_candidate_artifacts()

        decision[
            "promotion_decision"
        ] = {
            "promoted": True,
            "reason": (
                "No existing production model"
            )
        }

    else:

        comparison = (
            compare_models(
                production_metrics,
                candidate_metrics
            )
        )

        decision[
            "comparison"
        ] = comparison

        print(
            "\nProduction ROC-AUC:",
            production_metrics["roc_auc"]
        )

        print(
            "Candidate ROC-AUC:",
            candidate_metrics["roc_auc"]
        )

        print(
            "\nProduction Recall:",
            production_metrics["recall"]
        )

        print(
            "Candidate Recall:",
            candidate_metrics["recall"]
        )

        # ----------------------------------------------------
        # Promote or rollback
        # ----------------------------------------------------

        if comparison["candidate_better"]:

            print(
                "\nPROMOTION APPROVED"
            )

            promote_model_version(
                candidate_result[
                    "candidate_model_version"
                ]
            )

            publish_candidate_artifacts()

            decision[
                "promotion_decision"
            ] = {
                "promoted": True,
                "production_version_before": (
                    production_info["version"]
                ),
                "production_version_after": (
                    candidate_result[
                        "candidate_model_version"
                    ]
                ),
                "reason": (
                    "Candidate passed "
                    "candidate-versus-production "
                    "comparison"
                )
            }

        else:

            print(
                "\nPROMOTION REJECTED"
            )

            print(
                "Existing production model "
                "remains active."
            )

            decision[
                "promotion_decision"
            ] = {
                "promoted": False,
                "production_version_kept": (
                    production_info["version"]
                ),
                "candidate_version": (
                    candidate_result[
                        "candidate_model_version"
                    ]
                ),
                "reason": (
                    "Candidate did not pass "
                    "promotion criteria"
                )
            }

    # --------------------------------------------------------
    # 8. Save audit record
    # --------------------------------------------------------

    save_decision(
        decision
    )

    print("\n" + "=" * 60)
    print(
        "RETRAINING WORKFLOW COMPLETED"
    )
    print("=" * 60)

    return decision


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    run_retraining_workflow()