"""
CARA - Real-Time Inference API
FastAPI endpoint for all Phase 1 models
"""

import os
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import json

app = FastAPI(
    title="CARA - Cognitive & Academic Real-time Advisor",
    description="Real-time ML inference for student risk prediction",
    version="1.0.0"
)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "saved")
FEATURES_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "features")

# Load models at startup
models = {}
scalers = {}
feature_names = {}


@app.on_event("startup")
def load_models():
    global models, scalers, feature_names
    for name in ["dropout", "drift", "placement"]:
        try:
            model_path = os.path.join(MODELS_DIR, f"{name}_model.pkl")
            scaler_path = os.path.join(FEATURES_DIR, name, "scaler.pkl")
            feat_path = os.path.join(FEATURES_DIR, name, "feature_names.csv")

            if os.path.exists(model_path):
                models[name] = joblib.load(model_path)
                scalers[name] = joblib.load(scaler_path)
                feature_names[name] = pd.read_csv(feat_path)["0"].tolist()
                print(f"✅ Loaded {name} model")
            else:
                print(f"⚠️  {name} model not found at {model_path}")
        except Exception as e:
            print(f"❌ Error loading {name}: {e}")


# ── Input Schemas ──────────────────────────────────────────

class StudentFeatures(BaseModel):
    # Demographics
    num_of_prev_attempts: float = 0
    studied_credits: float = 60
    education_level: float = 2
    age_numeric: float = 0
    gender_binary: float = 0
    disability_binary: float = 0
    imd_numeric: float = 5

    # VLE / Clickstream
    total_clicks: float = 0
    active_days: float = 0
    avg_clicks_per_day: float = 0
    max_clicks_day: float = 0
    last_active_day: float = 0
    first_active_day: float = 0
    unique_resources: float = 0
    late_early_ratio: float = 1.0

    # Assessments
    avg_score: float = 50
    min_score: float = 0
    max_score: float = 100
    std_score: float = 10
    num_assessments: float = 0
    avg_days_early: float = 0
    late_submissions: float = 0
    score_trend: float = 0

    # Registration
    date_registration: float = -30
    registered_early: float = 1


class PredictionResponse(BaseModel):
    student_id: Optional[str]
    dropout_risk: Optional[float]
    dropout_alert: Optional[bool]
    drift_risk: Optional[float]
    drift_alert: Optional[bool]
    placement_score: Optional[float]
    placement_ready: Optional[bool]
    risk_level: str
    recommendations: list


# ── Helper ─────────────────────────────────────────────────

def predict_module(name, features_dict):
    if name not in models:
        return None, None
    feat_order = feature_names[name]
    x = np.array([[features_dict.get(f, 0) for f in feat_order]])
    x_scaled = scalers[name].transform(x)
    proba = models[name].predict_proba(x_scaled)[0][1]
    return float(proba), proba > 0.5


def get_recommendations(dropout_risk, drift_risk, placement_score):
    recs = []
    if dropout_risk and dropout_risk > 0.7:
        recs.append("🚨 High dropout risk — schedule counselor meeting immediately")
    elif dropout_risk and dropout_risk > 0.4:
        recs.append("⚠️ Moderate dropout risk — check in with student this week")

    if drift_risk and drift_risk > 0.6:
        recs.append("📉 Academic drift detected — review recent assignment scores")
        recs.append("📚 Recommend revisiting last 3 topics with tutor")

    if placement_score and placement_score < 0.4:
        recs.append("🎯 Low placement readiness — suggest 1 coding problem daily")
        recs.append("📝 Resume review recommended before next semester")
    elif placement_score and placement_score > 0.75:
        recs.append("✅ Student is placement-ready — connect with career cell")

    if not recs:
        recs.append("✅ Student is on track — continue monitoring")
    return recs


def compute_risk_level(dropout_risk, drift_risk):
    max_risk = max(dropout_risk or 0, drift_risk or 0)
    if max_risk > 0.7:
        return "HIGH"
    elif max_risk > 0.4:
        return "MEDIUM"
    return "LOW"


# ── Endpoints ──────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "service": "CARA - Cognitive & Academic Real-time Advisor",
        "version": "1.0.0",
        "models_loaded": list(models.keys()),
        "endpoints": ["/predict", "/predict/dropout", "/predict/drift",
                      "/predict/placement", "/health"]
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models": {k: "loaded" for k in models}
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_all(student: StudentFeatures, student_id: Optional[str] = None):
    """Run all three models on a single student."""
    feat_dict = student.dict()

    dropout_risk, dropout_alert = predict_module("dropout", feat_dict)
    drift_risk, drift_alert = predict_module("drift", feat_dict)
    placement_score, placement_ready = predict_module("placement", feat_dict)

    recs = get_recommendations(dropout_risk, drift_risk, placement_score)
    risk_level = compute_risk_level(dropout_risk, drift_risk)

    return PredictionResponse(
        student_id=student_id,
        dropout_risk=round(dropout_risk, 4) if dropout_risk else None,
        dropout_alert=dropout_alert,
        drift_risk=round(drift_risk, 4) if drift_risk else None,
        drift_alert=drift_alert,
        placement_score=round(placement_score, 4) if placement_score else None,
        placement_ready=placement_ready,
        risk_level=risk_level,
        recommendations=recs
    )


@app.post("/predict/dropout")
def predict_dropout(student: StudentFeatures):
    risk, alert = predict_module("dropout", student.dict())
    if risk is None:
        raise HTTPException(status_code=503, detail="Dropout model not loaded")
    return {"dropout_risk": round(risk, 4), "alert": alert,
            "risk_level": "HIGH" if risk > 0.7 else "MEDIUM" if risk > 0.4 else "LOW"}


@app.post("/predict/drift")
def predict_drift(student: StudentFeatures):
    risk, alert = predict_module("drift", student.dict())
    if risk is None:
        raise HTTPException(status_code=503, detail="Drift model not loaded")
    return {"drift_risk": round(risk, 4), "alert": alert}


@app.post("/predict/placement")
def predict_placement(student: StudentFeatures):
    score, ready = predict_module("placement", student.dict())
    if score is None:
        raise HTTPException(status_code=503, detail="Placement model not loaded")
    return {"placement_score": round(score, 4), "placement_ready": ready}


@app.get("/metrics")
def get_metrics():
    """Return saved training metrics for all models."""
    all_metrics = {}
    for name in ["dropout", "drift", "placement"]:
        path = os.path.join(MODELS_DIR, f"{name}_metrics.json")
        if os.path.exists(path):
            with open(path) as f:
                all_metrics[name] = json.load(f)
    return all_metrics


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
