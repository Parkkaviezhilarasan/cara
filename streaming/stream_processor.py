"""
CARA Phase 3 - Stream Processor
Processes real-time student events → predictions → alerts.
Runs as a background service alongside the dashboard.
"""

import os
import time
import json
import threading
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from collections import defaultdict, deque

MODELS_DIR   = os.path.join(os.path.dirname(__file__), "..", "models", "saved")
FEATURES_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "features")

# ── Shared prediction store ───────────────────────────────────────────────────
# student_id → latest predictions
prediction_store = {}
alert_queue      = deque(maxlen=50)
store_lock       = threading.Lock()


def load_models():
    """Load all trained models and scalers."""
    models, scalers, feat_names = {}, {}, {}
    modules = ["dropout", "drift", "placement", "burnout", "confusion", "isolation"]

    for name in modules:
        model_path  = os.path.join(MODELS_DIR, f"{name}_model.pkl")
        scaler_path = os.path.join(FEATURES_DIR, name, "scaler.pkl")
        feat_path   = os.path.join(FEATURES_DIR, name, "feature_names.csv")

        if all(os.path.exists(p) for p in [model_path, scaler_path, feat_path]):
            models[name]    = joblib.load(model_path)
            scalers[name]   = joblib.load(scaler_path)
            feat_names[name]= pd.read_csv(feat_path)["0"].tolist()
            print(f"  ✅ Loaded: {name}")
        else:
            print(f"  ⚠️  Missing: {name} (run run_all.py first)")

    return models, scalers, feat_names


def add_derived_features(feat: dict) -> dict:
    """Add Phase 2 + Phase 3 derived features."""
    avg_days_early    = feat.get("avg_days_early", 0)
    late_submissions  = feat.get("late_submissions", 0)
    num_assessments   = feat.get("num_assessments", 5)
    std_score         = feat.get("std_score", 10)
    last_active       = feat.get("last_active_day", 200)
    first_active      = feat.get("first_active_day", 5)
    score_trend       = feat.get("score_trend", 0)
    max_clicks_day    = feat.get("max_clicks_day", 20)
    avg_clicks_per_day= feat.get("avg_clicks_per_day", 10)
    late_early_ratio  = feat.get("late_early_ratio", 1.0)
    unique_resources  = feat.get("unique_resources", 20)
    active_days       = feat.get("active_days", 30)
    total_clicks      = feat.get("total_clicks", 100)

    # Burnout features
    feat["submission_pace_change"] = max(0, -avg_days_early)
    feat["late_submissions_trend"] = late_submissions / (num_assessments + 1)
    feat["score_consistency_drop"] = std_score
    feat["engagement_shrink"]      = 1 - (max(0, last_active - first_active) / 269)
    feat["night_activity_ratio"]   = min(1, late_submissions / (num_assessments + 1))

    # Confusion features
    feat["cramming_score"]         = min(10, max_clicks_day / (avg_clicks_per_day + 1))
    feat["score_drop_velocity"]    = max(0, -score_trend)
    feat["pre_deadline_spike"]     = max(0, late_early_ratio - 2.0)
    feat["score_variance_recent"]  = std_score

    # Isolation features
    feat["resource_diversity_drop"]= 1 - min(1, unique_resources / 50)
    feat["engagement_gap"]         = max(0, 269 - last_active) / 269
    feat["isolation_index"]        = feat["engagement_shrink"] * feat["resource_diversity_drop"]
    feat["social_withdrawal_score"]= (
        feat["engagement_shrink"] * 0.4 +
        feat["resource_diversity_drop"] * 0.3 +
        (1 - min(1, active_days / 100)) * 0.3
    )
    feat["late_registration_combo"]= (
        1 if (feat.get("date_registration", -30) > -5 and
              feat.get("registered_early", 1) == 0) else 0
    )

    # Fusion features (module scores computed inline)
    return feat


def predict_all(event: dict, models: dict, scalers: dict,
                feat_names: dict) -> dict:
    """Run all models on a single student event."""
    feat = add_derived_features(event.copy())
    scores = {}

    for module in models:
        try:
            x = np.array([[feat.get(f, 0) for f in feat_names[module]]])
            x_scaled = scalers[module].transform(x)
            scores[module] = round(float(
                models[module].predict_proba(x_scaled)[0][1]), 4)
        except Exception:
            scores[module] = 0.0

    # CARA Index (fusion)
    weights = {
        "dropout": 0.30, "burnout": 0.22, "drift": 0.18,
        "confusion": 0.12, "isolation": 0.12, "placement": 0.06
    }
    cara_index = sum(
        weights.get(k, 0) * (1 - v if k == "placement" else v)
        for k, v in scores.items()
        if k in weights
    ) * 100

    scores["cara_index"] = round(cara_index, 1)
    scores["student_id"] = event.get("id_student")
    scores["timestamp"]  = event.get("timestamp", datetime.now().isoformat())
    scores["final_result"] = event.get("final_result", "Unknown")
    scores["code_module"]  = event.get("code_module", "Unknown")

    return scores


def check_alerts(scores: dict) -> list:
    """Generate alerts for high-risk students."""
    alerts = []
    sid    = scores.get("student_id")

    if scores.get("cara_index", 0) >= 70:
        alerts.append({
            "student_id": sid,
            "level"     : "CRITICAL",
            "message"   : f"Student {sid} CARA Index: {scores['cara_index']:.0f}/100 — Immediate intervention needed",
            "timestamp" : scores["timestamp"],
        })
    if scores.get("dropout", 0) > 0.8:
        alerts.append({
            "student_id": sid,
            "level"     : "HIGH",
            "message"   : f"Student {sid} dropout risk: {scores['dropout']:.0%}",
            "timestamp" : scores["timestamp"],
        })
    if scores.get("burnout", 0) > 0.75:
        alerts.append({
            "student_id": sid,
            "level"     : "HIGH",
            "message"   : f"Student {sid} burnout detected: {scores['burnout']:.0%}",
            "timestamp" : scores["timestamp"],
        })
    return alerts


def processor_worker(models, scalers, feat_names, interval=0.5):
    """Background thread: consumes stream → generates predictions."""
    from streaming.simulator import get_latest_events, stream_active

    print("⚙️  Stream processor started...")
    processed = set()

    while True:
        events = get_latest_events(20)
        for event in events:
            key = (event.get("id_student"), event.get("timestamp"))
            if key in processed:
                continue

            scores = predict_all(event, models, scalers, feat_names)
            alerts = check_alerts(scores)

            with store_lock:
                prediction_store[event["id_student"]] = scores
                for alert in alerts:
                    alert_queue.append(alert)

            processed.add(key)

        time.sleep(interval)


def get_all_predictions() -> list:
    """Get all current predictions from store."""
    with store_lock:
        return list(prediction_store.values())


def get_recent_alerts(n: int = 10) -> list:
    """Get recent alerts."""
    with store_lock:
        return list(alert_queue)[-n:]


def get_student_prediction(student_id: int) -> dict:
    """Get prediction for a specific student."""
    with store_lock:
        return prediction_store.get(student_id, {})


def start_processor(models, scalers, feat_names):
    """Start the stream processor background thread."""
    t = threading.Thread(
        target=processor_worker,
        args=(models, scalers, feat_names),
        daemon=True
    )
    t.start()
    print("✅ Stream processor started")
    return t


if __name__ == "__main__":
    from streaming.simulator import start_stream, stop_stream
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    print("Loading models...")
    models, scalers, feat_names = load_models()

    print("Starting stream + processor...")
    start_stream(interval_seconds=0.3)
    start_processor(models, scalers, feat_names)

    print("Running for 10 seconds...")
    time.sleep(10)

    preds = get_all_predictions()
    print(f"\n✅ Predictions stored: {len(preds)} students")
    if preds:
        p = preds[0]
        print(f"Sample: Student {p['student_id']} "
              f"| Dropout: {p.get('dropout', 0):.0%} "
              f"| CARA: {p.get('cara_index', 0):.0f}/100")

    alerts = get_recent_alerts()
    print(f"\n🚨 Recent alerts: {len(alerts)}")
    for a in alerts[:3]:
        print(f"  [{a['level']}] {a['message']}")

    stop_stream()