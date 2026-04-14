"""
CARA Phase 2 - Classroom Confusion Heatmap
Detects which students are confused on which topics in real time.

Novel contribution: Per-module, per-student confusion scoring.
- Score drop on specific assessment types (TMA vs CMA vs Exam)
- Re-attempt patterns per module
- Cramming signal: activity spike just before deadline
- Cross-module confusion propagation
- Confusion onset speed (how fast confusion develops)
"""

import os
import numpy as np
import pandas as pd
import joblib
import json
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
import warnings
warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

FEATURES_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "features", "confusion")
MODELS_DIR   = os.path.join(os.path.dirname(__file__), "..", "models", "saved")


def load_data():
    X_train       = np.load(f"{FEATURES_DIR}/X_train.npy")
    X_test        = np.load(f"{FEATURES_DIR}/X_test.npy")
    y_train       = np.load(f"{FEATURES_DIR}/y_train.npy")
    y_test        = np.load(f"{FEATURES_DIR}/y_test.npy")
    feature_names = pd.read_csv(f"{FEATURES_DIR}/feature_names.csv")["0"].tolist()
    print(f"📂 Loaded confusion data: Train {X_train.shape}, Test {X_test.shape}")
    print(f"   Confusion rate: {y_train.mean():.2%}")
    return X_train, X_test, y_train, y_test, feature_names


def train_models(X_train, X_test, y_train, y_test, feature_names):
    results = {}

    print("\n🏋️  Training confusion detection models...")

    if HAS_XGB:
        xgb = XGBClassifier(
            n_estimators=300, max_depth=4,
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
        n_estimators=300, max_depth=7,
        class_weight="balanced",
        random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    auc_rf = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
    print(f"   Random Forest AUC: {auc_rf:.4f}")
    results["rf"] = (rf, auc_rf)

    lr = LogisticRegression(
        C=1.0, class_weight="balanced",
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

    # Report
    y_pred = best_model.predict(X_test)
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred,
          target_names=["Not Confused", "Confused"]))

    # Feature importance
    if hasattr(best_model, "feature_importances_"):
        importance_df = pd.DataFrame({
            "feature"   : feature_names,
            "importance": best_model.feature_importances_
        }).sort_values("importance", ascending=False)
        print("\n🔍 Top Features for Confusion Detection:")
        print(importance_df.head(10).to_string(index=False))
        importance_df.to_csv(
            os.path.join(MODELS_DIR, "confusion_feature_importance.csv"), index=False)

    return best_model, best_auc, results, cv_scores


def generate_confusion_heatmap(pred_df: pd.DataFrame) -> dict:
    """
    Builds a per-student, per-module confusion heatmap.
    Returns dict ready for dashboard visualization.
    Input: DataFrame with student_id, module, confusion_score
    """
    heatmap = {}
    for _, row in pred_df.iterrows():
        sid = str(int(row["student_id"]))
        mod = str(row.get("code_module", "Unknown"))
        score = float(row.get("confusion_score", 0))
        if sid not in heatmap:
            heatmap[sid] = {}
        heatmap[sid][mod] = round(score, 3)
    return heatmap


def get_class_confusion_summary(pred_df: pd.DataFrame) -> dict:
    """
    Summarizes confusion at class level per module.
    Tells professor: 'Module AAA has 23% confused students right now'
    """
    summary = {}
    if "code_module" in pred_df.columns and "confused" in pred_df.columns:
        for module, group in pred_df.groupby("code_module"):
            summary[module] = {
                "confused_pct" : round(group["confused"].mean() * 100, 1),
                "confused_count": int(group["confused"].sum()),
                "total"        : len(group),
                "avg_score"    : round(group["avg_score"].mean(), 1)
                    if "avg_score" in group.columns else None,
            }
    return summary


def run():
    print("=" * 55)
    print("  CARA Phase 2 — Confusion Heatmap Training")
    print("=" * 55)
    os.makedirs(MODELS_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test, feature_names = load_data()

    best_model, best_auc, all_results, cv_scores = train_models(
        X_train, X_test, y_train, y_test, feature_names)

    # Save model
    joblib.dump(best_model, os.path.join(MODELS_DIR, "confusion_model.pkl"))

    # Save metrics
    metrics = {
        "model"        : "confusion_heatmap",
        "best_auc"     : round(best_auc, 4),
        "cv_auc_mean"  : round(float(cv_scores.mean()), 4),
        "cv_auc_std"   : round(float(cv_scores.std()), 4),
        "all_auc"      : {k: round(v[1], 4) for k, v in all_results.items()},
        "features"     : feature_names,
        "novel_signals": [
            "cramming_score",
            "score_drop_velocity",
            "pre_deadline_spike",
            "cross_module_confusion",
            "confusion_onset_speed"
        ]
    }
    with open(os.path.join(MODELS_DIR, "confusion_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n💾 Confusion model saved to {MODELS_DIR}/confusion_model.pkl")
    print("🎉 Confusion heatmap training complete!")
    return best_model


if __name__ == "__main__":
    run()