"""
CARA - Feature Engineering (Phase 1 + 2 + 3)
Builds final feature matrix for all 7 models:
  Phase 1: Dropout, Drift, Placement
  Phase 2: Burnout, Confusion
  Phase 3: Isolation, Fusion (+ time-based split)
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
FEATURES_DIR  = os.path.join(os.path.dirname(__file__), "..", "data", "features")

# ── Phase 1 ───────────────────────────────────────────────────────────────────
DROPOUT_FEATURES = [
    "num_of_prev_attempts", "studied_credits", "education_level",
    "age_numeric", "gender_binary", "disability_binary", "imd_numeric",
    "total_clicks", "active_days", "avg_clicks_per_day", "max_clicks_day",
    "last_active_day", "first_active_day", "unique_resources", "late_early_ratio",
    "avg_score", "min_score", "max_score", "std_score", "num_assessments",
    "avg_days_early", "late_submissions", "score_trend",
    "date_registration", "registered_early"
]
DRIFT_FEATURES = [
    "total_clicks", "active_days", "avg_clicks_per_day",
    "late_early_ratio", "avg_score", "std_score", "score_trend",
    "late_submissions", "avg_days_early", "last_active_day"
]
PLACEMENT_FEATURES = [
    "num_of_prev_attempts", "studied_credits", "education_level",
    "avg_score", "max_score", "score_trend", "num_assessments",
    "total_clicks", "active_days", "late_submissions",
    "age_numeric", "imd_numeric"
]

# ── Phase 2 ───────────────────────────────────────────────────────────────────
BURNOUT_FEATURES = [
    "submission_pace_change", "late_submissions_trend", "score_consistency_drop",
    "engagement_shrink", "night_activity_ratio", "avg_days_early",
    "score_trend", "late_early_ratio", "active_days", "total_clicks",
    "std_score", "num_assessments", "avg_score", "imd_numeric", "num_of_prev_attempts",
]
CONFUSION_FEATURES = [
    "cramming_score", "score_drop_velocity", "pre_deadline_spike",
    "score_variance_recent", "min_score", "avg_score", "std_score",
    "late_submissions", "unique_resources", "avg_clicks_per_day",
    "score_trend", "num_assessments",
]

# ── Phase 3 ───────────────────────────────────────────────────────────────────
ISOLATION_FEATURES = [
    "resource_diversity_drop", "engagement_gap", "isolation_index",
    "social_withdrawal_score", "late_registration_combo",
    "unique_resources", "active_days", "total_clicks",
    "late_early_ratio", "first_active_day", "last_active_day",
    "num_of_prev_attempts", "imd_numeric",
]
FUSION_FEATURES = [
    # Inputs to fusion = raw signal proxies (NOT the model outputs)
    # This makes fusion learn from base signals, not circular predictions
    "avg_score", "score_trend", "total_clicks", "active_days",
    "late_submissions", "std_score", "engagement_shrink",
    "late_submissions_trend", "cramming_score", "social_withdrawal_score",
    "imd_numeric", "num_of_prev_attempts", "unique_resources",
]


def load_master():
    path = os.path.join(PROCESSED_DIR, "master_students.csv")
    df = pd.read_csv(path)
    print(f"📂 Loaded master dataset: {df.shape}")
    return df


# ── Phase 2 feature derivation ────────────────────────────────────────────────
def add_phase2_features(df):
    df = df.copy()
    df["submission_pace_change"] = np.where(df["avg_days_early"] < 0, np.abs(df["avg_days_early"]), 0)
    df["late_submissions_trend"] = df["late_submissions"] / (df["num_assessments"] + 1)
    df["score_consistency_drop"] = df["std_score"]
    df["engagement_shrink"]      = 1 - ((df["last_active_day"] - df["first_active_day"]).clip(lower=0) / 269)
    df["night_activity_ratio"]   = (df["late_submissions"] / (df["num_assessments"] + 1)).clip(0, 1)
    df["cramming_score"]         = (df["max_clicks_day"] / (df["avg_clicks_per_day"] + 1)).clip(0, 10)
    df["score_drop_velocity"]    = np.where(df["score_trend"] < 0, np.abs(df["score_trend"]), 0)
    df["pre_deadline_spike"]     = np.where(df["late_early_ratio"] > 2.0, df["late_early_ratio"], 0)
    df["score_variance_recent"]  = df["std_score"]
    return df


# ── Phase 3 feature derivation ────────────────────────────────────────────────
def add_phase3_features(df):
    df = df.copy()
    df["resource_diversity_drop"] = 1 - (df["unique_resources"] / (df["unique_resources"].max() + 1))
    df["engagement_gap"]          = (269 - df["last_active_day"]).clip(lower=0) / 269
    df["isolation_index"]         = df["engagement_shrink"] * df["resource_diversity_drop"]
    df["social_withdrawal_score"] = (
        df["engagement_shrink"] * 0.4 +
        df["resource_diversity_drop"] * 0.3 +
        (1 - (df["active_days"] / (df["active_days"].max() + 1))) * 0.3
    )
    df["late_registration_combo"] = (
        (df["date_registration"] > -5) & (df["registered_early"] == 0)
    ).astype(int)
    return df


# ── Label creators ────────────────────────────────────────────────────────────
def create_drift_label(df):
    drift = ((df["score_trend"] < -0.5) & (df["late_early_ratio"] < 0.5) &
             (df["avg_score"] < df["avg_score"].median())).astype(int)
    print(f"   Drift rate: {drift.mean():.2%}")
    return drift

def create_placement_label(df):
    label = ((df["final_result"] == "Distinction") |
             ((df["final_result"] == "Pass") & (df["avg_score"] > 70))).astype(int)
    print(f"   Placement ready rate: {label.mean():.2%}")
    return label

def create_burnout_label(df):
    s1 = (df["score_trend"] < -0.3).astype(int)
    s2 = (df["late_submissions_trend"] > 0.15).astype(int)
    s3 = (df["engagement_shrink"] > 0.3).astype(int)
    s4 = (df["avg_score"] < df["avg_score"].quantile(0.40)).astype(int)
    burnout = ((s1 + s2 + s3 + s4) >= 2).astype(int)
    print(f"   Burnout rate: {burnout.mean():.2%}")
    return burnout

def create_confusion_label(df):
    s1 = (df["cramming_score"] > df["cramming_score"].quantile(0.65)).astype(int)
    s2 = (df["std_score"] > df["std_score"].quantile(0.65)).astype(int)
    s3 = (df["score_drop_velocity"] > 0).astype(int)
    s4 = (df["unique_resources"] > df["unique_resources"].quantile(0.60)).astype(int)
    confused = ((s1 + s2 + s3 + s4) >= 2).astype(int)
    print(f"   Confusion rate: {confused.mean():.2%}")
    return confused

def create_isolation_label(df):
    s1 = (df["resource_diversity_drop"] > df["resource_diversity_drop"].quantile(0.65)).astype(int)
    s2 = (df["engagement_gap"] > df["engagement_gap"].quantile(0.65)).astype(int)
    s3 = (df["social_withdrawal_score"] > df["social_withdrawal_score"].quantile(0.65)).astype(int)
    s4 = (df["active_days"] < df["active_days"].quantile(0.35)).astype(int)
    isolated = ((s1 + s2 + s3 + s4) >= 2).astype(int)
    print(f"   Isolation rate: {isolated.mean():.2%}")
    return isolated

def create_fusion_target(df):
    """
    CARA Risk Index as regression target (0-1).
    Weighted combination of all risk signals.
    """
    dropout_proxy   = (df["final_result"].isin(["Fail", "Withdrawn"])).astype(float)
    burnout_proxy   = (df["score_trend"] < -0.3).astype(float)
    drift_proxy     = ((df["score_trend"] < -0.5) & (df["late_early_ratio"] < 0.5)).astype(float)
    confusion_proxy = (df["std_score"] > df["std_score"].quantile(0.65)).astype(float)
    placement_proxy = 1 - ((df["final_result"].isin(["Pass", "Distinction"]))).astype(float)

    target = (
        0.30 * dropout_proxy +
        0.22 * burnout_proxy +
        0.18 * drift_proxy +
        0.12 * confusion_proxy +
        0.12 * placement_proxy +
        0.06 * (1 - (df["avg_score"] / 100))
    )
    print(f"   Fusion target range: {target.min():.3f} - {target.max():.3f}")
    return target


# ── Core prepare function ─────────────────────────────────────────────────────
def prepare_features(df, feature_cols, label_col, time_based=False):
    X = df[feature_cols].copy()
    y = label_col

    for col in X.columns:
        q99 = X[col].quantile(0.99)
        q01 = X[col].quantile(0.01)
        X[col] = X[col].clip(q01, q99)

    if time_based:
        # ✅ TIME-BASED SPLIT: train on first 80%, test on last 20%
        # Fixes AUC leakage — model must predict FUTURE students
        split = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42,
            stratify=y if y.nunique() <= 10 else None)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns.tolist()


def save_split(name, X_tr, X_te, y_tr, y_te, scaler, cols):
    path = os.path.join(FEATURES_DIR, name)
    os.makedirs(path, exist_ok=True)
    np.save(f"{path}/X_train.npy", X_tr)
    np.save(f"{path}/X_test.npy",  X_te)
    np.save(f"{path}/y_train.npy", y_tr)
    np.save(f"{path}/y_test.npy",  y_te)
    joblib.dump(scaler, f"{path}/scaler.pkl")
    pd.Series(cols).to_csv(f"{path}/feature_names.csv", index=False)
    print(f"   ✅ Saved {name} features → {path}")
    print(f"      Train: {X_tr.shape}, Test: {X_te.shape}")
    y_arr = np.array(y_tr)
    print(f"      Label balance: {y_arr.mean():.2%} positive")


def run():
    os.makedirs(FEATURES_DIR, exist_ok=True)
    df = load_master()

    # ── Phase 1 ──────────────────────────────────────────────
    print("\n🔧 Preparing DROPOUT features...")
    X_tr, X_te, y_tr, y_te, sc, cols = prepare_features(df, DROPOUT_FEATURES, df["dropout"])
    save_split("dropout", X_tr, X_te, y_tr, y_te, sc, cols)

    print("\n🔧 Preparing ACADEMIC DRIFT features...")
    X_tr, X_te, y_tr, y_te, sc, cols = prepare_features(df, DRIFT_FEATURES, create_drift_label(df))
    save_split("drift", X_tr, X_te, y_tr, y_te, sc, cols)

    print("\n🔧 Preparing PLACEMENT RADAR features...")
    X_tr, X_te, y_tr, y_te, sc, cols = prepare_features(df, PLACEMENT_FEATURES, create_placement_label(df))
    save_split("placement", X_tr, X_te, y_tr, y_te, sc, cols)

    # ── Phase 2 ──────────────────────────────────────────────
    df2 = add_phase2_features(df)

    print("\n🔧 Preparing BURNOUT features (Phase 2)...")
    X_tr, X_te, y_tr, y_te, sc, cols = prepare_features(df2, BURNOUT_FEATURES, create_burnout_label(df2))
    save_split("burnout", X_tr, X_te, y_tr, y_te, sc, cols)

    print("\n🔧 Preparing CONFUSION HEATMAP features (Phase 2)...")
    X_tr, X_te, y_tr, y_te, sc, cols = prepare_features(df2, CONFUSION_FEATURES, create_confusion_label(df2))
    save_split("confusion", X_tr, X_te, y_tr, y_te, sc, cols)

    # ── Phase 3 ──────────────────────────────────────────────
    df3 = add_phase3_features(df2)

    print("\n🔧 Preparing SOCIAL ISOLATION features (Phase 3)...")
    X_tr, X_te, y_tr, y_te, sc, cols = prepare_features(df3, ISOLATION_FEATURES, create_isolation_label(df3))
    save_split("isolation", X_tr, X_te, y_tr, y_te, sc, cols)

    print("\n🔧 Preparing CROSS-SIGNAL FUSION features (Phase 3 — TIME-BASED SPLIT)...")
    fusion_target = create_fusion_target(df3)
    X_tr, X_te, y_tr, y_te, sc, cols = prepare_features(
        df3, FUSION_FEATURES, fusion_target, time_based=True)
    save_split("fusion", X_tr, X_te, y_tr, y_te, sc, cols)

    print("\n🎉 Feature engineering complete! (Phase 1 + 2 + 3)")


if __name__ == "__main__":
    run()