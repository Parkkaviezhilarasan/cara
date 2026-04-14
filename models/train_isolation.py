"""
CARA Phase 3 - Social Isolation Detector
Detects students withdrawing socially from academic life.

Novel contribution: Behavioral withdrawal pattern detection using:
- Decreasing unique resource diversity
- Late registration + early disengagement combo
- Low engagement span relative to course length
- Submission isolation patterns
- Cross-module disengagement signal
"""

import os
import numpy as np
import pandas as pd
import joblib
import json
from sklearn.ensemble import RandomForestClassifier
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

FEATURES_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "features", "isolation")
MODELS_DIR   = os.path.join(os.path.dirname(__file__), "..", "models", "saved")


def load_data():
    X_train       = np.load(f"{FEATURES_DIR}/X_train.npy")
    X_test        = np.load(f"{FEATURES_DIR}/X_test.npy")
    y_train       = np.load(f"{FEATURES_DIR}/y_train.npy")
    y_test        = np.load(f"{FEATURES_DIR}/y_test.npy")
    feature_names = pd.read_csv(f"{FEATURES_DIR}/feature_names.csv")["0"].tolist()
    print(f"📂 Loaded isolation data: Train {X_train.shape}, Test {X_test.shape}")
    print(f"   Isolation rate: {y_train.mean():.2%}")
    return X_train, X_test, y_train, y_test, feature_names


def train_models(X_train, X_test, y_train, y_test, feature_names):
    results = {}
    print("\n🏋️  Training social isolation models...")

    if HAS_XGB:
        xgb = XGBClassifier(
            n_estimators=300, max_depth=5,
            learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False, eval_metric="logloss",
            scale_pos_weight=(1 - y_train.mean()) / (y_train.mean() + 1e-6),
            random_state=42
        )
        xgb.fit(X_train, y_train)
        auc = roc_auc_score(y_test, xgb.predict_proba(X_test)[:, 1])
        print(f"   XGBoost AUC: {auc:.4f}")
        results["xgb"] = (xgb, auc)

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=8, class_weight="balanced",
        random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    auc_rf = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
    print(f"   Random Forest AUC: {auc_rf:.4f}")
    results["rf"] = (rf, auc_rf)

    lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    auc_lr = roc_auc_score(y_test, lr.predict_proba(X_test)[:, 1])
    print(f"   Logistic Regression AUC: {auc_lr:.4f}")
    results["lr"] = (lr, auc_lr)

    best_name  = max(results, key=lambda k: results[k][1])
    best_model, best_auc = results[best_name]
    print(f"\n🏆 Best model: {best_name} (AUC: {best_auc:.4f})")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(best_model, X_train, y_train,
                                cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"   5-Fold CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    y_pred = best_model.predict(X_test)
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred,
          target_names=["Not Isolated", "Socially Isolated"]))

    if hasattr(best_model, "feature_importances_"):
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": best_model.feature_importances_
        }).sort_values("importance", ascending=False)
        print("\n🔍 Top Features for Isolation Detection:")
        print(importance_df.head(10).to_string(index=False))
        importance_df.to_csv(
            os.path.join(MODELS_DIR, "isolation_feature_importance.csv"), index=False)

    return best_model, best_auc, results, cv_scores


def run():
    print("=" * 55)
    print("  CARA Phase 3 — Social Isolation Detector")
    print("=" * 55)
    os.makedirs(MODELS_DIR, exist_ok=True)
    X_train, X_test, y_train, y_test, feature_names = load_data()
    best_model, best_auc, all_results, cv_scores = train_models(
        X_train, X_test, y_train, y_test, feature_names)

    joblib.dump(best_model, os.path.join(MODELS_DIR, "isolation_model.pkl"))
    metrics = {
        "model": "social_isolation", "best_auc": round(best_auc, 4),
        "cv_auc_mean": round(float(cv_scores.mean()), 4),
        "cv_auc_std": round(float(cv_scores.std()), 4),
        "all_auc": {k: round(v[1], 4) for k, v in all_results.items()},
        "features": feature_names,
    }
    with open(os.path.join(MODELS_DIR, "isolation_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n💾 Isolation model saved to {MODELS_DIR}/isolation_model.pkl")
    print("🎉 Social isolation detector training complete!")
    return best_model


if __name__ == "__main__":
    run()