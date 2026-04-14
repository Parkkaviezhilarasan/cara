"""
CARA - Data Preprocessing
Merges and cleans all OULAD tables into a unified student DataFrame
"""

import os
import pandas as pd
import numpy as np

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")


def load_raw():
    print("📂 Loading raw OULAD tables...")
    tables = {}
    for fname in ["studentInfo", "studentVle", "studentAssessment",
                  "assessments", "studentRegistration"]:
        path = os.path.join(RAW_DIR, f"{fname}.csv")
        tables[fname] = pd.read_csv(path)
        print(f"   ✅ {fname}: {tables[fname].shape}")
    return tables


def build_vle_features(student_vle):
    """Aggregate clickstream data per student."""
    print("\n🔧 Building VLE (clickstream) features...")
    grp = student_vle.groupby("id_student")
    vle_feats = pd.DataFrame({
        "id_student": grp["id_student"].first(),
        "total_clicks": grp["sum_click"].sum(),
        "active_days": grp["date"].nunique(),
        "avg_clicks_per_day": grp["sum_click"].mean(),
        "max_clicks_day": grp["sum_click"].max(),
        "last_active_day": grp["date"].max(),
        "first_active_day": grp["date"].min(),
        "unique_resources": grp["id_site"].nunique(),
    }).reset_index(drop=True)

    # Engagement trend: early vs late activity ratio
    early = student_vle[student_vle["date"] <= 90].groupby("id_student")["sum_click"].sum()
    late = student_vle[student_vle["date"] > 90].groupby("id_student")["sum_click"].sum()
    trend = (late / (early + 1)).rename("late_early_ratio")
    vle_feats = vle_feats.merge(trend, on="id_student", how="left")

    print(f"   ✅ VLE features: {vle_feats.shape}")
    return vle_feats


def build_assessment_features(student_assessment, assessments):
    """Aggregate assessment scores and submission patterns."""
    print("\n🔧 Building assessment features...")
    merged = student_assessment.merge(assessments[["id_assessment", "date", "weight"]],
                                       on="id_assessment", how="left")
    merged["days_early"] = merged["date"] - merged["date_submitted"]

    grp = merged.groupby("id_student")
    assess_feats = pd.DataFrame({
        "id_student": grp["id_student"].first(),
        "avg_score": grp["score"].mean(),
        "min_score": grp["score"].min(),
        "max_score": grp["score"].max(),
        "std_score": grp["score"].std().fillna(0),
        "num_assessments": grp["score"].count(),
        "avg_days_early": grp["days_early"].mean(),
        "late_submissions": (grp["days_early"].apply(lambda x: (x < 0).sum())),
        "score_trend": grp["score"].apply(
            lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) > 1 else 0),
    }).reset_index(drop=True)

    print(f"   ✅ Assessment features: {assess_feats.shape}")
    return assess_feats


def build_registration_features(student_reg):
    """Registration timing features."""
    print("\n🔧 Building registration features...")
    reg_feats = student_reg[["id_student", "date_registration", "date_unregistration"]].copy()
    reg_feats["registered_early"] = (reg_feats["date_registration"] < 0).astype(int)
    reg_feats["unregistered"] = reg_feats["date_unregistration"].notna().astype(int)
    reg_feats = reg_feats.drop(columns=["date_unregistration"])
    print(f"   ✅ Registration features: {reg_feats.shape}")
    return reg_feats


def encode_student_info(student_info):
    """Encode categorical variables in studentInfo."""
    print("\n🔧 Encoding student demographic features...")
    df = student_info.copy()

    # Target variable
    df["dropout"] = (df["final_result"] == "Withdrawn").astype(int)
    df["passed"] = (df["final_result"].isin(["Pass", "Distinction"])).astype(int)

    # Encode categoricals
    edu_map = {
        "No Formal quals": 0,
        "Lower Than A Level": 1,
        "A Level or Equivalent": 2,
        "HE Qualification": 3,
        "Post Graduate Qualification": 4
    }
    df["education_level"] = df["highest_education"].map(edu_map).fillna(1)

    age_map = {"0-35": 0, "35-55": 1, "55<=": 2}
    df["age_numeric"] = df["age_band"].map(age_map).fillna(0)

    df["gender_binary"] = (df["gender"] == "M").astype(int)
    df["disability_binary"] = (df["disability"] == "Y").astype(int)

    imd_map = {
        "0-10%": 1, "10-20%": 2, "20-30%": 3, "30-40%": 4, "40-50%": 5,
        "50-60%": 6, "60-70%": 7, "70-80%": 8, "80-90%": 9, "90-100%": 10
    }
    df["imd_numeric"] = df["imd_band"].map(imd_map).fillna(5)

    keep = ["id_student", "num_of_prev_attempts", "studied_credits",
            "education_level", "age_numeric", "gender_binary",
            "disability_binary", "imd_numeric", "dropout", "passed",
            "final_result", "code_module", "code_presentation"]
    return df[keep]


def merge_all(tables):
    """Merge all feature sets into one master DataFrame."""
    print("\n🔗 Merging all features...")
    info = encode_student_info(tables["studentInfo"])
    vle = build_vle_features(tables["studentVle"])
    assess = build_assessment_features(tables["studentAssessment"], tables["assessments"])
    reg = build_registration_features(tables["studentRegistration"])

    master = info \
        .merge(vle, on="id_student", how="left") \
        .merge(assess, on="id_student", how="left") \
        .merge(reg, on="id_student", how="left")

    # Fill missing (students with no VLE/assessment data)
    numeric_cols = master.select_dtypes(include=[np.number]).columns
    master[numeric_cols] = master[numeric_cols].fillna(0)

    print(f"\n✅ Master dataset: {master.shape}")
    print(f"   Dropout rate: {master['dropout'].mean():.2%}")
    print(f"   Pass rate: {master['passed'].mean():.2%}")
    return master


def save_processed(master):
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    path = os.path.join(PROCESSED_DIR, "master_students.csv")
    master.to_csv(path, index=False)
    print(f"\n💾 Saved to {path}")
    return path


def run():
    tables = load_raw()
    master = merge_all(tables)
    save_processed(master)
    print("\n🎉 Preprocessing complete!")
    return master


if __name__ == "__main__":
    run()
