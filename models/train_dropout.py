"""
CARA - Train Dropout Prediction Model
Uses XGBoost + Random Forest ensemble for best AUC
"""

import os
import numpy as np
import pandas as pd
import joblib
import json
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, roc_auc_score,
                              confusion_matrix, roc_curve)
from sklearn.calibration import CalibratedClassifierCV
import warnings
warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("⚠️  XGBoost not installed. Using GradientBoosting instead.")

FEATURES_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "features", "dropout")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "saved")


def load_data():
    X_train = np.load(f"{FEATURES_DIR}/X_train.npy")
    X_test = np.load(f"{FEATURES_DIR}/X_test.npy")
    y_train = np.load(f"{FEATURES_DIR}/y_train.npy")
    y_test = np.load(f"{FEATURES_DIR}/y_test.npy")
    feature_names = pd.read_csv(f"{FEATURES_DIR}/feature_names.csv")["0"].tolist()
    print(f"📂 Loaded dropout data: Train {X_train.shape}, Test {X_test.shape}")
    print(f"   Positive rate train: {y_train.mean():.2%}")
    return X_train, X_test, y_train, y_test, feature_names


def build_models():
    models = []

    # Model 1: XGBoost or GradientBoosting
    if HAS_XGB:
        xgb = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42
        )
        models.append(("xgb", xgb))
    else:
        gb = GradientBoostingClassifier(
            n_estimators=200, max_depth=5,
            learning_rate=0.05, random_state=42
        )
        models.append(("gb", gb))

    # Model 2: Random Forest
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=10,
        min_samples_leaf=5, class_weight="balanced",
        random_state=42, n_jobs=-1
    )
    models.append(("rf", rf))

    # Model 3: Logistic Regression (calibrated)
    lr = LogisticRegression(
        C=1.0, class_weight="balanced",
        max_iter=1000, random_state=42
    )
    models.append(("lr", lr))

    return models


def train_and_evaluate(X_train, X_test, y_train, y_test, feature_names):
    os.makedirs(MODELS_DIR, exist_ok=True)
    models = build_models()
    results = {}

    print("\n🏋️  Training individual models...")
    trained = []
    for name, model in models:
        print(f"\n   Training {name}...")
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        print(f"   ✅ {name} AUC: {auc:.4f}")
        results[name] = auc
        trained.append((name, model))

    # Ensemble
    print("\n🔗 Building ensemble (Voting Classifier)...")
    ensemble = VotingClassifier(
        estimators=trained, voting="soft"
    )
    ensemble.fit(X_train, y_train)
    proba_ens = ensemble.predict_proba(X_test)[:, 1]
    auc_ens = roc_auc_score(y_test, proba_ens)
    print(f"   ✅ Ensemble AUC: {auc_ens:.4f}")
    results["ensemble"] = auc_ens

    # Best model
    best_name = max(results, key=results.get)
    print(f"\n🏆 Best model: {best_name} (AUC: {results[best_name]:.4f})")

    # Detailed report
    best_model = ensemble if best_name == "ensemble" else dict(trained)[best_name]
    y_pred = best_model.predict(X_test)
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Dropout", "Dropout"]))

    # Feature importance (from RF)
    rf_model = dict(trained)["rf"]
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": rf_model.feature_importances_
    }).sort_values("importance", ascending=False)
    print("\n🔍 Top 10 Features:")
    print(importance_df.head(10).to_string(index=False))

    # Save
    joblib.dump(ensemble, os.path.join(MODELS_DIR, "dropout_model.pkl"))
    joblib.dump(rf_model, os.path.join(MODELS_DIR, "dropout_rf.pkl"))
    importance_df.to_csv(os.path.join(MODELS_DIR, "dropout_feature_importance.csv"), index=False)

    metrics = {
        "model": "dropout_prediction",
        "auc_scores": {k: round(v, 4) for k, v in results.items()},
        "best_auc": round(results[best_name], 4),
        "best_model": best_name,
        "train_size": int(X_train.shape[0]),
        "test_size": int(X_test.shape[0])
    }
    with open(os.path.join(MODELS_DIR, "dropout_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n💾 Model saved to {MODELS_DIR}/dropout_model.pkl")
    return ensemble, results


def run():
    print("=" * 55)
    print("  CARA — Dropout Prediction Model Training")
    print("=" * 55)
    X_train, X_test, y_train, y_test, feature_names = load_data()
    model, results = train_and_evaluate(X_train, X_test, y_train, y_test, feature_names)
    print("\n🎉 Dropout model training complete!")
    return model


if __name__ == "__main__":
    run()
