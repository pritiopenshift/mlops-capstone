"""
app.py — Stage 4.1: FastAPI inference service.
Implement GET /health and POST /predict, then demonstrate it from the operations notebook.

Run:  uvicorn app:app --reload
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
THRESHOLD = 0.5

app = FastAPI(title="Hospital Readmission Predictor", version="1.0")


class PredictRequest(BaseModel):
    features: dict = Field(..., description="Raw encounter features (column -> value)")


# TODO (Stage 4.1):
# - Lazily load artifacts/best_model.pkl and artifacts/input_columns.json.
# - GET  /health  -> {"status": ..., "model_loaded": bool}.
# - POST /predict -> align the incoming features to the training columns (missing -> NaN; the
#   pipeline imputes), return {"readmission_probability", "readmitted_30d", "threshold"}.
#   Validate the payload (reject an empty features dict with 422) and log every prediction to
#   artifacts/predictions.log (governance). Note: JSON has no NaN, so clients send null / omit fields.
"""
app.py — Stage 4.1: FastAPI inference service.

Implements:
- GET /health
- POST /predict
- Request validation
- Missing-field handling
- Prediction logging

Run:
    uvicorn app:app --reload
"""

import json
import logging
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS / "best_model.pkl"
COLUMNS_PATH = ARTIFACTS / "input_columns.json"
LOG_PATH = ARTIFACTS / "predictions.log"

THRESHOLD = 0.5


# ---------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------

app = FastAPI(
    title="Hospital Readmission Predictor",
    version="1.0"
)


# ---------------------------------------------------------
# Request schema
# ---------------------------------------------------------

class PredictRequest(BaseModel):
    features: dict = Field(
        ...,
        description="Raw encounter features (column -> value)"
    )


# ---------------------------------------------------------
# Lazy model loading
# ---------------------------------------------------------

_model = None
_input_columns = None


def load_artifacts():
    """
    Load the trained model and input-column list only when required.
    """

    global _model, _input_columns

    if _model is None:

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {MODEL_PATH}"
            )

        if not COLUMNS_PATH.exists():
            raise FileNotFoundError(
                f"Input columns file not found: {COLUMNS_PATH}"
            )

        _model = joblib.load(MODEL_PATH)

        with open(COLUMNS_PATH, "r", encoding="utf-8") as f:
            _input_columns = json.load(f)

    return _model, _input_columns


# ---------------------------------------------------------
# Prediction logging
# ---------------------------------------------------------

def log_prediction(features, probability, prediction):
    """
    Log every prediction for governance/evidence.
    """

    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    record = {
        "features": features,
        "readmission_probability": float(probability),
        "readmitted_30d": int(prediction),
        "threshold": THRESHOLD
    }

    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


# ---------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------

@app.get("/health")
def health():

    try:
        load_artifacts()

        return {
            "status": "ok",
            "model_loaded": True
        }

    except Exception as e:

        return {
            "status": "error",
            "model_loaded": False,
            "detail": str(e)
        }


# ---------------------------------------------------------
# Prediction endpoint
# ---------------------------------------------------------

@app.post("/predict")
def predict(request: PredictRequest):

    # Explicit empty-payload validation
    if not request.features:
        raise HTTPException(
            status_code=422,
            detail="features must contain at least one field"
        )

    try:

        model, input_columns = load_artifacts()

        # -------------------------------------------------
        # Align incoming request with training columns
        # -------------------------------------------------

        row = {}

        for column in input_columns:
            row[column] = request.features.get(column, None)

        df = pd.DataFrame([row], columns=input_columns)

        # -------------------------------------------------
        # Prediction
        # -------------------------------------------------

        probability = float(
            model.predict_proba(df)[0][1]
        )

        prediction = int(
            probability >= THRESHOLD
        )

        # -------------------------------------------------
        # Governance logging
        # -------------------------------------------------

        log_prediction(
            request.features,
            probability,
            prediction
        )

        return {
            "readmission_probability": round(probability, 6),
            "readmitted_30d": prediction,
            "threshold": THRESHOLD
        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )