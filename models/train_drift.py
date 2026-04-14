"""
CARA - Train Academic Drift Detector
Detects students whose performance is declining in real time
"""

import os
import numpy as np
import pandas as pd
import joblib
import json
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import SVC
from sklearn.metrics import classification_report, roc_auc_score
import warnings
warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

FEATURES_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "features", "drift")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "saved")


def load_data():
    X_train = np.load(f"{FEATURES_DIR}/X_train.npy")
    X_test = np.load(f"{FEATURES_DIR}/X_test.npy")
    y_train = np.load(f"{FEATURES_DIR}/y_train.npy")
    y_test = np.load(f"{FEATURES_DIR}/y_test.npy")
    feature_names = pd.read_csv(f"{FEATURES_DIR}/feature_names.csv")["0"].tolist()
    print(f"📂 Loaded drift data: Train {X_train.shape}, Test {X_test.shape}")
    return X_train, X_test, y_train, y_test, feature_names


def train_supervised(X_train, X_test, y_train, y_test, feature_names):
    """Supervised drift classification."""
    print("\n🏋️  Training supervised drift detector...")
    results = {}

    # XGBoost / RF
    if HAS_XGB:
        xgb = XGBClassifier(
            n_estimators=200, max_depth=5,
            learning_rate=0.05, use_label_encoder=False,
            eval_metric="logloss", random_state=42
        )
        xgb.fit(X_train, y_train)
        auc = roc_auc_score(y_test, xgb.predict_proba(X_test)[:, 1])
        print(f"   XGBoost AUC: {auc:.4f}")
        results["xgb"] = (xgb, auc)

    rf = RandomForestClassifier(
        n_estimators=200, max_depth=8,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    auc_rf = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
    print(f"   Random Forest AUC: {auc_rf:.4f}")
    results["rf"] = (rf, auc_rf)

    best_name = max(results, key=lambda k: results[k][1])
    best_model, best_auc = results[best_name]
    print(f"\n🏆 Best supervised model: {best_name} (AUC: {best_auc:.4f})")

    y_pred = best_model.predict(X_test)
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Drift", "Drifting"]))

    return best_model, best_auc, feature_names


def train_anomaly_detector(X_train):
    """
    Unsupervised anomaly detection for drift.
    Catches students whose behavior deviates from normal pattern.
    Novel for real-time use: no labels needed.
    """
    print("\n🔍 Training anomaly-based drift detector (Isolation Forest)...")
    iso = IsolationForest(
        n_estimators=200,
        contamination=0.15,
        random_state=42
    )
    iso.fit(X_train)
    print("   ✅ Isolation Forest trained")
    return iso


def run():
    print("=" * 55)
    print("  CARA — Academic Drift Detection Model Training")
    print("=" * 55)
    os.makedirs(MODELS_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test, feature_names = load_data()

    # Supervised
    best_model, best_auc, _ = train_supervised(
        X_train, X_test, y_train, y_test, feature_names)

    # Unsupervised anomaly
    iso_model = train_anomaly_detector(X_train)

    # Feature importance
    if hasattr(best_model, "feature_importances_"):
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": best_model.feature_importances_
        }).sort_values("importance", ascending=False)
        print("\n🔍 Top Features for Drift Detection:")
        print(importance_df.head(8).to_string(index=False))
        importance_df.to_csv(
            os.path.join(MODELS_DIR, "drift_feature_importance.csv"), index=False)

    # Save models
    joblib.dump(best_model, os.path.join(MODELS_DIR, "drift_model.pkl"))
    joblib.dump(iso_model, os.path.join(MODELS_DIR, "drift_anomaly.pkl"))

    metrics = {
        "model": "academic_drift",
        "supervised_auc": round(best_auc, 4),
        "anomaly_model": "IsolationForest",
        "contamination": 0.15
    }
    with open(os.path.join(MODELS_DIR, "drift_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n💾 Models saved to {MODELS_DIR}")
    print("🎉 Drift model training complete!")
    return best_model, iso_model


if __name__ == "__main__":
    run()
