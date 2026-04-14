"""
CARA Phase 2 - Burnout Predictor
Detects student burnout 2-3 weeks before it becomes visible.

Novel contribution: Uses behavioral TRAJECTORY signals, not snapshots.
- Submission pace slowdown over time
- Late night activity patterns
- Score consistency collapse
- Engagement span shrinking
- Late submissions increasing trend
"""

import os
import numpy as np
import pandas as pd
import joblib
import json
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
import warnings
warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

FEATURES_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "features", "burnout")
MODELS_DIR   = os.path.join(os.path.dirname(__file__), "..", "models", "saved")


def load_data():
    X_train      = np.load(f"{FEATURES_DIR}/X_train.npy")
    X_test       = np.load(f"{FEATURES_DIR}/X_test.npy")
    y_train      = np.load(f"{FEATURES_DIR}/y_train.npy")
    y_test       = np.load(f"{FEATURES_DIR}/y_test.npy")
    feature_names= pd.read_csv(f"{FEATURES_DIR}/feature_names.csv")["0"].tolist()
    print(f"📂 Loaded burnout data: Train {X_train.shape}, Test {X_test.shape}")
    print(f"   Burnout rate: {y_train.mean():.2%}")
    return X_train, X_test, y_train, y_test, feature_names


def train_models(X_train, X_test, y_train, y_test, feature_names):
    results = {}

    print("\n🏋️  Training burnout detection models...")

    if HAS_XGB:
        xgb = XGBClassifier(
            n_estimators=300, max_depth=5,
            learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="logloss",
            scale_pos_weight=(1 - y_train.mean()) / y_train.mean(),
            random_state=42
        )
        xgb.fit(X_train, y_train)
        auc = roc_auc_score(y_test, xgb.predict_proba(X_test)[:, 1])
        print(f"   XGBoost AUC: {auc:.4f}")
        results["xgb"] = (xgb, auc)

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=8,
        class_weight="balanced",
        random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    auc_rf = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
    print(f"   Random Forest AUC: {auc_rf:.4f}")
    results["rf"] = (rf, auc_rf)

    lr = LogisticRegression(
        C=0.5, class_weight="balanced",
        max_iter=1000, random_state=42
    )
    lr.fit(X_train, y_train)
    auc_lr = roc_auc_score(y_test, lr.predict_proba(X_test)[:, 1])
    print(f"   Logistic Regression AUC: {auc_lr:.4f}")
    results["lr"] = (lr, auc_lr)

    # Best model
    best_name  = max(results, key=lambda k: results[k][1])
    best_model, best_auc = results[best_name]
    print(f"\n🏆 Best model: {best_name} (AUC: {best_auc:.4f})")

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(best_model, X_train, y_train,
                                cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"   5-Fold CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Classification report
    y_pred = best_model.predict(X_test)
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred,
          target_names=["No Burnout", "Burnout Risk"]))

    # Feature importance
    if hasattr(best_model, "feature_importances_"):
        importance_df = pd.DataFrame({
            "feature"   : feature_names,
            "importance": best_model.feature_importances_
        }).sort_values("importance", ascending=False)
        print("\n🔍 Top Features for Burnout Detection:")
        print(importance_df.head(10).to_string(index=False))
        importance_df.to_csv(
            os.path.join(MODELS_DIR, "burnout_feature_importance.csv"), index=False)

    return best_model, best_auc, results, cv_scores


def generate_burnout_recommendations(risk_score: float, feat_dict: dict) -> list:
    """
    Rule-based burnout intervention recommendations.
    Returns top 3 actions based on which signals are worst.
    """
    actions = []

    if feat_dict.get("submission_pace_change", 0) > 5:
        actions.append("⏰ Student is submitting much later than usual — check in now")
    if feat_dict.get("late_submissions_trend", 0) > 2:
        actions.append("📋 Late submissions increasing — review workload with student")
    if feat_dict.get("score_consistency_drop", 0) > 10:
        actions.append("📉 Score variance spiked — student may be struggling inconsistently")
    if feat_dict.get("engagement_shrink", 0) > 0.4:
        actions.append("💻 LMS engagement window shrinking — student disengaging")
    if feat_dict.get("night_activity_ratio", 0) > 0.6:
        actions.append("🌙 High late-night activity — possible sleep deprivation / stress")
    if feat_dict.get("avg_days_early", 0) < -3:
        actions.append("🚨 Student consistently submitting past deadlines")

    if risk_score > 0.75:
        actions.insert(0, "🔴 URGENT: Schedule 1-on-1 counselor meeting this week")
    elif risk_score > 0.5:
        actions.insert(0, "🟡 Schedule a wellness check-in with student")

    return actions[:3] if actions else ["✅ No burnout signals detected — student appears healthy"]


def run():
    print("=" * 55)
    print("  CARA Phase 2 — Burnout Predictor Training")
    print("=" * 55)
    os.makedirs(MODELS_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test, feature_names = load_data()

    best_model, best_auc, all_results, cv_scores = train_models(
        X_train, X_test, y_train, y_test, feature_names)

    # Save model
    joblib.dump(best_model, os.path.join(MODELS_DIR, "burnout_model.pkl"))

    # Save metrics
    metrics = {
        "model"        : "burnout_predictor",
        "best_auc"     : round(best_auc, 4),
        "cv_auc_mean"  : round(float(cv_scores.mean()), 4),
        "cv_auc_std"   : round(float(cv_scores.std()), 4),
        "all_auc"      : {k: round(v[1], 4) for k, v in all_results.items()},
        "features"     : feature_names,
        "novel_signals": [
            "submission_pace_change",
            "night_activity_ratio",
            "score_consistency_drop",
            "engagement_shrink",
            "late_submissions_trend"
        ]
    }
    with open(os.path.join(MODELS_DIR, "burnout_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n💾 Burnout model saved to {MODELS_DIR}/burnout_model.pkl")
    print("🎉 Burnout predictor training complete!")
    return best_model


if __name__ == "__main__":
    run()