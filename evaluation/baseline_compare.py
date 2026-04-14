"""
CARA - Baseline Comparison for Research Paper
Compares CARA multi-signal approach vs single-signal baselines.
This is the core experiment section of the research paper.

Baselines:
  B1: Logistic Regression on demographics only
  B2: Random Forest on LMS clicks only
  B3: XGBoost on assessment scores only
  B4: Best single-signal model (all features, single model)
  CARA: Multi-signal ensemble (our approach)
"""

import os
import numpy as np
import pandas as pd
import json
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
import warnings
warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

FEATURES_DIR  = os.path.join(os.path.dirname(__file__), "..", "data", "features", "dropout")
RESULTS_DIR   = os.path.join(os.path.dirname(__file__), "..", "data", "evaluation")

# Feature group definitions (matching dropout scaler)
DEMOGRAPHIC_COLS = [0, 1, 2, 3, 4, 5, 6]          # indices in feature array
LMS_COLS         = [7, 8, 9, 10, 11, 12, 13, 14]   # VLE features
ASSESSMENT_COLS  = [15, 16, 17, 18, 19, 20, 21, 22] # score features


def load_data():
    X_train = np.load(f"{FEATURES_DIR}/X_train.npy")
    X_test  = np.load(f"{FEATURES_DIR}/X_test.npy")
    y_train = np.load(f"{FEATURES_DIR}/y_train.npy")
    y_test  = np.load(f"{FEATURES_DIR}/y_test.npy")
    feat_names = pd.read_csv(f"{FEATURES_DIR}/feature_names.csv")["0"].tolist()
    return X_train, X_test, y_train, y_test, feat_names


def train_baseline(X_train, X_test, y_train, y_test, name: str, col_idx=None):
    """Train and evaluate a single baseline model."""
    if col_idx is not None:
        # Use subset of features
        X_tr = X_train[:, col_idx]
        X_te = X_test[:, col_idx]
    else:
        X_tr = X_train
        X_te = X_test

    models = {
        "lr" : LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        "rf" : RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                      random_state=42, n_jobs=-1),
    }
    if HAS_XGB:
        models["xgb"] = XGBClassifier(
            n_estimators=100, use_label_encoder=False,
            eval_metric="logloss", random_state=42)

    best_auc  = 0
    best_name = ""
    results   = {}

    for mname, model in models.items():
        model.fit(X_tr, y_train)
        proba = model.predict_proba(X_te)[:, 1]
        auc   = roc_auc_score(y_test, proba)
        f1    = f1_score(y_test, model.predict(X_te), average="macro")
        results[mname] = {"auc": round(auc, 4), "f1": round(f1, 4)}
        if auc > best_auc:
            best_auc  = auc
            best_name = mname

    return {
        "baseline": name,
        "best_model": best_name,
        "best_auc"  : round(best_auc, 4),
        "all_models": results,
        "n_features": X_tr.shape[1],
    }


def run_cara_full(X_train, X_test, y_train, y_test):
    """Evaluate CARA full multi-signal approach."""
    import joblib, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    model_path = os.path.join(os.path.dirname(__file__),
                              "..", "models", "saved", "dropout_model.pkl")
    if not os.path.exists(model_path):
        print("⚠️  CARA model not found. Run run_all.py first.")
        return None

    model = joblib.load(model_path)
    proba = model.predict_proba(X_test)[:, 1]
    auc   = roc_auc_score(y_test, proba)
    f1    = f1_score(y_test, model.predict(X_test), average="macro")

    return {
        "baseline"  : "CARA Multi-Signal Ensemble",
        "best_model": "voting_ensemble",
        "best_auc"  : round(auc, 4),
        "f1"        : round(f1, 4),
        "n_features": X_test.shape[1],
    }


def run():
    print("=" * 60)
    print("  CARA — Baseline Comparison Evaluation")
    print("=" * 60)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test, feat_names = load_data()
    print(f"📂 Data: Train {X_train.shape}, Test {X_test.shape}")
    print(f"   At-risk rate: {y_test.mean():.2%}\n")

    results = []

    # B1: Demographics only
    print("📊 B1: Demographics only (age, gender, education, IMD)...")
    r = train_baseline(X_train, X_test, y_train, y_test,
                       "B1: Demographics Only", DEMOGRAPHIC_COLS)
    print(f"   Best AUC: {r['best_auc']}")
    results.append(r)

    # B2: LMS clicks only
    print("📊 B2: LMS Activity only (clicks, active days, resources)...")
    r = train_baseline(X_train, X_test, y_train, y_test,
                       "B2: LMS Activity Only", LMS_COLS)
    print(f"   Best AUC: {r['best_auc']}")
    results.append(r)

    # B3: Assessment scores only
    print("📊 B3: Assessment Scores only (avg, min, max, trend)...")
    r = train_baseline(X_train, X_test, y_train, y_test,
                       "B3: Assessment Scores Only", ASSESSMENT_COLS)
    print(f"   Best AUC: {r['best_auc']}")
    results.append(r)

    # B4: All features, single best model
    print("📊 B4: All features, single model (best of LR/RF/XGB)...")
    r = train_baseline(X_train, X_test, y_train, y_test,
                       "B4: All Features Single Model", None)
    print(f"   Best AUC: {r['best_auc']}")
    results.append(r)

    # CARA: Full multi-signal ensemble
    print("📊 CARA: Multi-signal ensemble (our approach)...")
    cara_result = run_cara_full(X_train, X_test, y_train, y_test)
    if cara_result:
        print(f"   Best AUC: {cara_result['best_auc']}")
        results.append(cara_result)

    # Print comparison table
    print("\n" + "=" * 60)
    print("  COMPARISON RESULTS")
    print("=" * 60)
    print(f"{'Model':<40} {'AUC':>8} {'Features':>10}")
    print("-" * 60)
    for r in results:
        print(f"{r['baseline']:<40} {r['best_auc']:>8.4f} {r['n_features']:>10}")

    # Improvement over best baseline
    if cara_result and len(results) > 1:
        best_baseline = max(r["best_auc"] for r in results[:-1])
        improvement   = cara_result["best_auc"] - best_baseline
        print(f"\n✅ CARA improvement over best baseline: +{improvement:.4f} AUC")

    # Save results
    out_path = os.path.join(RESULTS_DIR, "baseline_comparison.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n💾 Results saved: {out_path}")

    # Save as CSV for paper table
    df = pd.DataFrame([{
        "Model"   : r["baseline"],
        "AUC"     : r["best_auc"],
        "Features": r["n_features"],
    } for r in results])
    df.to_csv(os.path.join(RESULTS_DIR, "baseline_comparison.csv"), index=False)
    print(f"💾 CSV saved for paper table.")
    return results


if __name__ == "__main__":
    run()