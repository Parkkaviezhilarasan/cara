"""
CARA - Train Placement Readiness Radar
Predicts student placement readiness in real time
"""

import os
import numpy as np
import pandas as pd
import joblib
import json
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
import warnings
warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

FEATURES_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "features", "placement")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "saved")


def load_data():
    X_train = np.load(f"{FEATURES_DIR}/X_train.npy")
    X_test = np.load(f"{FEATURES_DIR}/X_test.npy")
    y_train = np.load(f"{FEATURES_DIR}/y_train.npy")
    y_test = np.load(f"{FEATURES_DIR}/y_test.npy")
    feature_names = pd.read_csv(f"{FEATURES_DIR}/feature_names.csv")["0"].tolist()
    print(f"📂 Loaded placement data: Train {X_train.shape}, Test {X_test.shape}")
    print(f"   Placement ready rate: {y_train.mean():.2%}")
    return X_train, X_test, y_train, y_test, feature_names


def train_models(X_train, X_test, y_train, y_test, feature_names):
    results = {}

    if HAS_XGB:
        xgb = XGBClassifier(
            n_estimators=300, max_depth=6,
            learning_rate=0.05, subsample=0.8,
            use_label_encoder=False, eval_metric="logloss",
            random_state=42
        )
        xgb.fit(X_train, y_train)
        auc = roc_auc_score(y_test, xgb.predict_proba(X_test)[:, 1])
        print(f"   XGBoost AUC: {auc:.4f}")
        results["xgb"] = (xgb, auc)

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=10,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    auc_rf = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
    print(f"   Random Forest AUC: {auc_rf:.4f}")
    results["rf"] = (rf, auc_rf)

    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    auc_lr = roc_auc_score(y_test, lr.predict_proba(X_test)[:, 1])
    print(f"   Logistic Regression AUC: {auc_lr:.4f}")
    results["lr"] = (lr, auc_lr)

    best_name = max(results, key=lambda k: results[k][1])
    best_model, best_auc = results[best_name]
    print(f"\n🏆 Best model: {best_name} (AUC: {best_auc:.4f})")

    y_pred = best_model.predict(X_test)
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred,
          target_names=["Not Ready", "Placement Ready"]))

    # Feature importance
    if hasattr(best_model, "feature_importances_"):
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": best_model.feature_importances_
        }).sort_values("importance", ascending=False)
        print("\n🔍 Top Features for Placement Readiness:")
        print(importance_df.head(8).to_string(index=False))
        importance_df.to_csv(
            os.path.join(MODELS_DIR, "placement_feature_importance.csv"), index=False)

    return best_model, best_auc, results


def run():
    print("=" * 55)
    print("  CARA — Placement Readiness Radar Training")
    print("=" * 55)
    os.makedirs(MODELS_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test, feature_names = load_data()

    print("\n🏋️  Training placement models...")
    best_model, best_auc, all_results = train_models(
        X_train, X_test, y_train, y_test, feature_names)

    joblib.dump(best_model, os.path.join(MODELS_DIR, "placement_model.pkl"))

    metrics = {
        "model": "placement_radar",
        "best_auc": round(best_auc, 4),
        "all_auc": {k: round(v[1], 4) for k, v in all_results.items()}
    }
    with open(os.path.join(MODELS_DIR, "placement_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n💾 Model saved to {MODELS_DIR}/placement_model.pkl")
    print("🎉 Placement radar training complete!")
    return best_model


if __name__ == "__main__":
    run()
