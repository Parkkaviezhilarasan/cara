"""
CARA - Dashboard (Final)
Auto-loads from data daily — no manual sliders, no 3-second refresh.
Live Feed + Student Search + CARA Risk Index
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import json

st.set_page_config(
    page_title="CARA - Student Risk Dashboard",
    page_icon="🎓",
    layout="wide"
)

MODELS_DIR    = os.path.join(os.path.dirname(__file__), "..", "models", "saved")
FEATURES_DIR  = os.path.join(os.path.dirname(__file__), "..", "data", "features")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")


# ── Load models (cached permanently until restart) ────────────────────────────
@st.cache_resource
def load_all_models():
    models, scalers, feat_names = {}, {}, {}
    for name in ["dropout", "drift", "placement", "burnout", "confusion", "isolation"]:
        try:
            models[name]     = joblib.load(f"{MODELS_DIR}/{name}_model.pkl")
            scalers[name]    = joblib.load(f"{FEATURES_DIR}/{name}/scaler.pkl")
            feat_names[name] = pd.read_csv(
                f"{FEATURES_DIR}/{name}/feature_names.csv")["0"].tolist()
        except Exception as e:
            st.warning(f"⚠️ {name}: {e}")
    return models, scalers, feat_names


# ── Load student data (cached for 24 hours) ───────────────────────────────────
@st.cache_data(ttl=86400)
def load_students():
    path = os.path.join(PROCESSED_DIR, "master_students.csv")
    return pd.read_csv(path) if os.path.exists(path) else None


# ── Feature derivation ────────────────────────────────────────────────────────
def add_all_features(feat: dict) -> dict:
    avg_days_early     = feat.get("avg_days_early", 0)
    late_submissions   = feat.get("late_submissions", 0)
    num_assessments    = feat.get("num_assessments", 5)
    std_score          = feat.get("std_score", 10)
    last_active        = feat.get("last_active_day", 200)
    first_active       = feat.get("first_active_day", 5)
    score_trend        = feat.get("score_trend", 0)
    max_clicks_day     = feat.get("max_clicks_day", 20)
    avg_clicks_per_day = feat.get("avg_clicks_per_day", 10)
    late_early_ratio   = feat.get("late_early_ratio", 1.0)
    unique_resources   = feat.get("unique_resources", 20)
    active_days        = feat.get("active_days", 30)

    feat["submission_pace_change"]  = max(0, -avg_days_early)
    feat["late_submissions_trend"]  = late_submissions / (num_assessments + 1)
    feat["score_consistency_drop"]  = std_score
    feat["engagement_shrink"]       = 1 - (max(0, last_active - first_active) / 269)
    feat["night_activity_ratio"]    = min(1, late_submissions / (num_assessments + 1))
    feat["cramming_score"]          = min(10, max_clicks_day / (avg_clicks_per_day + 1))
    feat["score_drop_velocity"]     = max(0, -score_trend)
    feat["pre_deadline_spike"]      = max(0, late_early_ratio - 2.0)
    feat["score_variance_recent"]   = std_score
    feat["resource_diversity_drop"] = 1 - min(1, unique_resources / 50)
    feat["engagement_gap"]          = max(0, 269 - last_active) / 269
    feat["isolation_index"]         = feat["engagement_shrink"] * feat["resource_diversity_drop"]
    feat["social_withdrawal_score"] = (
        feat["engagement_shrink"] * 0.4 +
        feat["resource_diversity_drop"] * 0.3 +
        (1 - min(1, active_days / 100)) * 0.3
    )
    feat["late_registration_combo"] = int(
        feat.get("date_registration", -30) > -5 and
        feat.get("registered_early", 1) == 0
    )
    return feat


def predict_student(feat_dict, models, scalers, feat_names):
    feat   = add_all_features(feat_dict.copy())
    scores = {}
    for module in models:
        try:
            x    = np.array([[feat.get(f, 0) for f in feat_names[module]]])
            x_sc = scalers[module].transform(x)
            scores[module] = round(float(
                models[module].predict_proba(x_sc)[0][1]), 4)
        except Exception:
            scores[module] = 0.0

    weights = {
        "dropout": 0.30, "burnout": 0.22, "drift": 0.18,
        "confusion": 0.12, "isolation": 0.12, "placement": 0.06
    }
    cara = sum(
        weights.get(k, 0) * (1 - v if k == "placement" else v)
        for k, v in scores.items() if k in weights
    ) * 100
    scores["cara_index"] = round(cara, 1)
    return scores


def cara_priority(idx):
    if idx >= 70: return "🔴 CRITICAL"
    if idx >= 50: return "🟠 HIGH"
    if idx >= 30: return "🟡 MEDIUM"
    return "🟢 LOW"


# ── Fast vectorized feature derivation ───────────────────────────────────────
def add_all_features_vectorized(df):
    df = df.copy()
    df["submission_pace_change"]  = np.where(df["avg_days_early"] < 0, np.abs(df["avg_days_early"]), 0)
    df["late_submissions_trend"]  = df["late_submissions"] / (df["num_assessments"] + 1)
    df["score_consistency_drop"]  = df["std_score"]
    df["engagement_shrink"]       = 1 - ((df["last_active_day"] - df["first_active_day"]).clip(lower=0) / 269)
    df["night_activity_ratio"]    = (df["late_submissions"] / (df["num_assessments"] + 1)).clip(0, 1)
    df["cramming_score"]          = (df["max_clicks_day"] / (df["avg_clicks_per_day"] + 1)).clip(0, 10)
    df["score_drop_velocity"]     = np.where(df["score_trend"] < 0, np.abs(df["score_trend"]), 0)
    df["pre_deadline_spike"]      = np.where(df["late_early_ratio"] > 2.0, df["late_early_ratio"], 0)
    df["score_variance_recent"]   = df["std_score"]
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


# ── Batch predictions — cached for 24 hours ───────────────────────────────────
@st.cache_data(ttl=86400)
def get_all_predictions(_df, _models, _scalers, _feat_names):
    """
    Vectorized batch prediction — 100x faster than row-by-row.
    Runs all 6 models on entire dataset at once.
    Cached for 24 hours.
    """
    df_feat = add_all_features_vectorized(_df)

    results = {
        "student_id"  : _df["id_student"].astype(int).values,
        "final_result": _df["final_result"].fillna("?").values,
        "code_module" : _df["code_module"].fillna("?").values if "code_module" in _df.columns else ["?"]*len(_df),
        "avg_score"   : _df["avg_score"].fillna(0).values if "avg_score" in _df.columns else [0]*len(_df),
        "active_days" : _df["active_days"].fillna(0).values if "active_days" in _df.columns else [0]*len(_df),
        "score_trend" : _df["score_trend"].fillna(0).values if "score_trend" in _df.columns else [0]*len(_df),
    }

    for module in _models:
        try:
            feat_cols = _feat_names[module]
            X = df_feat[feat_cols].fillna(0).values
            X_scaled = _scalers[module].transform(X)
            proba = _models[module].predict_proba(X_scaled)[:, 1]
            results[module] = np.round(proba, 4)
        except Exception:
            results[module] = np.zeros(len(_df))

    pred_df = pd.DataFrame(results)

    weights = {"dropout":0.30,"burnout":0.22,"drift":0.18,
               "confusion":0.12,"isolation":0.12,"placement":0.06}
    cara = np.zeros(len(pred_df))
    for mod, w in weights.items():
        if mod in pred_df.columns:
            vals = pred_df[mod].values
            cara += w * (1 - vals if mod == "placement" else vals)
    pred_df["cara_index"] = np.round(cara * 100, 1)
    return pred_df


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🎓 CARA — Cognitive & Academic Real-time Advisor")
st.markdown("*Phase 1 + 2 + 3 — Daily Feed | Student Search | CARA Risk Index*")

models, scalers, feat_names = load_all_models()
df = load_students()

# Manual refresh button in sidebar
with st.sidebar:
    st.markdown("### ⚙️ Controls")
    if st.button("🔄 Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.caption("Data refreshes once per day automatically, or click above to force refresh.")
    st.markdown("---")
    st.markdown("### 📊 System Status")
    for name in ["dropout", "drift", "placement", "burnout", "confusion", "isolation"]:
        status = "✅" if name in models else "❌"
        st.caption(f"{status} {name.capitalize()} model")

tabs = st.tabs([
    "📊 Class Overview",
    "🔍 Student Search",
    "🔥 Burnout Radar",
    "🧩 Confusion Heatmap",
    "🧍 Isolation Monitor",
    "⚡ CARA Index",
    "📈 Model Metrics"
])


# ── Tab 1: Class Overview ─────────────────────────────────────────────────────
with tabs[0]:
    st.subheader("📊 Class-level Risk Dashboard")
    st.caption("Predictions computed once daily. Click 'Refresh Data' in sidebar to update.")

    if df is not None and models:
        with st.spinner("Loading predictions..."):
            pred_df = get_all_predictions(df, models, scalers, feat_names)

        # KPI metrics
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("🚨 Dropout Risk",
                  (pred_df["dropout"] > 0.7).sum(),
                  f"{(pred_df['dropout'] > 0.7).mean():.0%} of class")
        c2.metric("📉 Drift",
                  (pred_df["drift"] > 0.6).sum(),
                  f"{(pred_df['drift'] > 0.6).mean():.0%} of class")
        c3.metric("✅ Placement Ready",
                  (pred_df["placement"] > 0.7).sum(),
                  f"{(pred_df['placement'] > 0.7).mean():.0%} of class")
        c4.metric("🔥 Burnout Risk",
                  (pred_df["burnout"] > 0.6).sum(),
                  f"{(pred_df['burnout'] > 0.6).mean():.0%} of class")
        c5.metric("🧩 Confused",
                  (pred_df["confusion"] > 0.6).sum(),
                  f"{(pred_df['confusion'] > 0.6).mean():.0%} of class")
        c6.metric("🧍 Isolated",
                  (pred_df["isolation"] > 0.6).sum(),
                  f"{(pred_df['isolation'] > 0.6).mean():.0%} of class")

        st.markdown("---")

        # Risk distribution charts
        st.subheader("Risk Distribution")
        col1, col2 = st.columns(2)
        with col1:
            bins = pd.cut(pred_df["dropout"], bins=5).value_counts().sort_index()
            bins.index = bins.index.astype(str)
            st.bar_chart(bins.rename("Dropout Risk Distribution"))
        with col2:
            bins2 = pd.cut(pred_df["burnout"], bins=5).value_counts().sort_index()
            bins2.index = bins2.index.astype(str)
            st.bar_chart(bins2.rename("Burnout Risk Distribution"))

        st.markdown("---")

        # CARA priority breakdown
        st.subheader("⚡ CARA Risk Index — Class Priority")
        pred_df["Priority"] = pred_df["cara_index"].apply(cara_priority)
        pc = pred_df["Priority"].value_counts()
        pc.index = pc.index.astype(str)
        st.bar_chart(pc)

        st.markdown("---")

        # Urgent attention table
        st.subheader("🚨 Students Needing Immediate Attention")
        critical = pred_df[pred_df["cara_index"] >= 50].sort_values(
            "cara_index", ascending=False).head(15)
        if not critical.empty:
            display_cols = [c for c in [
                "student_id", "cara_index", "dropout", "burnout",
                "confusion", "isolation", "final_result"
            ] if c in critical.columns]
            st.dataframe(
                critical[display_cols].style.background_gradient(
                    subset=["cara_index"], cmap="Reds"),
                use_container_width=True)
        else:
            st.success("✅ No critical students right now!")
    else:
        st.info("Run `python run_all.py` first.")
        st.code("python run_all.py")


# ── Tab 2: Student Search ─────────────────────────────────────────────────────
with tabs[1]:
    st.subheader("🔍 Search Student by ID")
    st.markdown("Select a student ID — all values auto-loaded, instant prediction across all 6 modules.")

    if df is not None and models:
        student_ids = sorted(df["id_student"].astype(int).tolist())

        col1, col2 = st.columns([1, 3])
        with col1:
            selected_id = st.number_input(
                "Student ID",
                min_value=int(min(student_ids)),
                max_value=int(max(student_ids)),
                value=int(student_ids[0])
            )

        student_row = df[df["id_student"] == selected_id]

        if not student_row.empty:
            row = student_row.iloc[0]

            st.markdown("---")
            st.subheader(f"📋 Student #{int(selected_id)} — Auto-loaded Profile")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Final Result",  str(row.get("final_result", "?")))
            c2.metric("Avg Score",     f"{row.get('avg_score', 0):.1f}")
            c3.metric("Active Days",   f"{row.get('active_days', 0):.0f}")
            c4.metric("Total Clicks",  f"{row.get('total_clicks', 0):.0f}")

            c5, c6, c7, c8 = st.columns(4)
            c5.metric("Score Trend",   f"{row.get('score_trend', 0):.2f}")
            c6.metric("Late Subs",     f"{row.get('late_submissions', 0):.0f}")
            c7.metric("Module",        str(row.get("code_module", "?")))
            c8.metric("IMD Band",      f"{row.get('imd_numeric', 5):.0f}/10")

            st.markdown("---")
            st.subheader("🤖 Predicted Risk Scores — All 6 Modules")

            with st.spinner("Computing predictions..."):
                scores = predict_student(row.to_dict(), models, scalers, feat_names)

            cara = scores["cara_index"]
            st.markdown(f"### ⚡ CARA Risk Index: **{cara:.1f}/100** — {cara_priority(cara)}")
            st.progress(min(cara / 100, 1.0))

            st.markdown("---")
            c1, c2, c3, c4, c5, c6 = st.columns(6)
            for col, mod, label in [
                (c1, "dropout",   "🚨 Dropout"),
                (c2, "drift",     "📉 Drift"),
                (c3, "placement", "✅ Placement"),
                (c4, "burnout",   "🔥 Burnout"),
                (c5, "confusion", "🧩 Confusion"),
                (c6, "isolation", "🧍 Isolation"),
            ]:
                val = scores.get(mod, 0)
                col.metric(label, f"{val:.0%}")
                col.progress(float(val))

            st.markdown("---")
            st.subheader("💡 Recommendations")
            if scores.get("dropout", 0) > 0.7:
                st.error("🚨 **Critical:** Immediate counselor intervention required")
            elif scores.get("dropout", 0) > 0.4:
                st.warning("⚠️ **Dropout Watch:** Check in within 1 week")
            if scores.get("burnout", 0) > 0.6:
                st.error("🔥 **Burnout Detected:** Schedule wellness check immediately")
            elif scores.get("burnout", 0) > 0.35:
                st.warning("🟡 **Burnout Risk:** Monitor submission patterns this week")
            if scores.get("confusion", 0) > 0.6:
                st.warning("🧩 **Confusion Signal:** Review specific topic areas with student")
            if scores.get("isolation", 0) > 0.6:
                st.warning("🧍 **Isolation Signal:** Student withdrawing — reach out socially")
            if scores.get("drift", 0) > 0.6:
                st.warning("📉 **Academic Drift:** Performance declining from own baseline")
            if scores.get("placement", 0) < 0.4:
                st.info("🎯 **Placement:** Recommend daily coding practice + resume update")
            if cara < 30:
                st.success("✅ Student is on track across all modules!")
        else:
            st.warning(f"Student ID {selected_id} not found.")
    else:
        st.info("Run `python run_all.py` first.")


# ── Tab 3: Burnout Radar ──────────────────────────────────────────────────────
with tabs[2]:
    st.subheader("🔥 Burnout Radar — Class Overview")
    st.markdown("Detects behavioral collapse patterns **2-3 weeks before visible failure**")

    if df is not None and "burnout" in models:
        with st.spinner("Loading burnout data..."):
            pred_df = get_all_predictions(df, models, scalers, feat_names)

        high = (pred_df["burnout"] > 0.6).sum()
        med  = ((pred_df["burnout"] > 0.35) & (pred_df["burnout"] <= 0.6)).sum()

        c1, c2, c3 = st.columns(3)
        c1.metric("🔴 High Burnout Risk", high,   f"{high/len(pred_df):.0%} of class")
        c2.metric("🟡 Medium Risk",        med,    f"{med/len(pred_df):.0%} of class")
        c3.metric("📊 Class Avg Score",    f"{pred_df['burnout'].mean():.2f}")

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            bins = pd.cut(pred_df["burnout"], bins=5).value_counts().sort_index()
            bins.index = bins.index.astype(str)
            st.subheader("Burnout Distribution")
            st.bar_chart(bins)
        with col2:
            st.subheader("High Risk Students — Score Trend")
            top_burn = pred_df[pred_df["burnout"] > 0.5].nlargest(10, "burnout")[
                ["student_id", "burnout", "avg_score", "score_trend", "active_days"]]
            st.dataframe(top_burn, use_container_width=True)

        st.markdown("---")
        st.subheader("🔥 Students at High Burnout Risk")
        urgent = pred_df[pred_df["burnout"] > 0.6].sort_values(
            "burnout", ascending=False).head(15)
        if not urgent.empty:
            cols = [c for c in ["student_id", "burnout", "dropout",
                                "cara_index", "final_result"] if c in urgent.columns]
            st.dataframe(urgent[cols].style.background_gradient(
                subset=["burnout"], cmap="Oranges"), use_container_width=True)
        else:
            st.success("✅ No high burnout risk students!")

        st.markdown("---")
        st.subheader("📋 Burnout Signal Meanings")
        st.markdown("""
        | Signal | What It Means |
        |--------|--------------|
        | **Submission pace change** | Submitting much later than their own early baseline |
        | **Late submissions trend** | Increasingly missing deadlines over time |
        | **Engagement shrink** | Active window on LMS getting shorter each week |
        | **Score consistency drop** | Scoring wildly — some good, some terrible |
        | **Night activity ratio** | Working late nights = stress overload signal |
        """)


# ── Tab 4: Confusion Heatmap ──────────────────────────────────────────────────
with tabs[3]:
    st.subheader("🧩 Confusion Heatmap — Topic-level Detection")
    st.markdown("Identifies students who are **cramming + scoring inconsistently** across topics")

    if df is not None and "confusion" in models:
        with st.spinner("Loading confusion data..."):
            pred_df = get_all_predictions(df, models, scalers, feat_names)

        high = (pred_df["confusion"] > 0.6).sum()
        c1, c2, c3 = st.columns(3)
        c1.metric("🧩 Confused Students", high, f"{high/len(pred_df):.0%} of class")
        c2.metric("📊 Avg Cramming Score",
                  f"{pred_df['confusion'].mean():.2f}")
        c3.metric("🔴 Critical (>0.8)", (pred_df["confusion"] > 0.8).sum())

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            if "code_module" in pred_df.columns:
                st.subheader("Confusion by Module")
                mod_conf = pred_df.groupby("code_module")["confusion"].mean().sort_values(ascending=False)
                mod_conf.index = mod_conf.index.astype(str)
                st.bar_chart(mod_conf)
        with col2:
            st.subheader("Confusion Distribution")
            bins = pd.cut(pred_df["confusion"], bins=5).value_counts().sort_index()
            bins.index = bins.index.astype(str)
            st.bar_chart(bins)

        st.markdown("---")
        st.subheader("🧩 Most Confused Students")
        confused = pred_df[pred_df["confusion"] > 0.5].sort_values(
            "confusion", ascending=False).head(15)
        if not confused.empty:
            cols = [c for c in ["student_id", "confusion", "dropout",
                                "cara_index", "final_result"] if c in confused.columns]
            st.dataframe(confused[cols].style.background_gradient(
                subset=["confusion"], cmap="Purples"), use_container_width=True)
        else:
            st.success("✅ No high confusion signals!")

        st.markdown("---")
        st.subheader("📋 Confusion Signal Meanings")
        st.markdown("""
        | Signal | What It Means |
        |--------|--------------|
        | **Cramming score** | Click spike just before deadline = panic studying |
        | **Score drop velocity** | Scores falling fast = losing grip on material |
        | **Pre-deadline spike** | Most activity in final days before submission |
        | **Score variance** | Understands some topics, completely lost on others |
        | **Unique resources** | Searching many different resources = can't find answer |
        """)


# ── Tab 5: Isolation Monitor ──────────────────────────────────────────────────
with tabs[4]:
    st.subheader("🧍 Social Isolation Monitor")
    st.markdown("Detects students **withdrawing socially** from academic life")

    if df is not None and "isolation" in models:
        with st.spinner("Loading isolation data..."):
            pred_df = get_all_predictions(df, models, scalers, feat_names)

        high = (pred_df["isolation"] > 0.6).sum()
        c1, c2, c3 = st.columns(3)
        c1.metric("🧍 Isolated Students",  high, f"{high/len(pred_df):.0%} of class")
        c2.metric("📊 Avg Isolation Score", f"{pred_df['isolation'].mean():.2f}")
        c3.metric("🔴 Critical (>0.8)",     (pred_df["isolation"] > 0.8).sum())

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Isolation Distribution")
            bins = pd.cut(pred_df["isolation"], bins=5).value_counts().sort_index()
            bins.index = bins.index.astype(str)
            st.bar_chart(bins)
        with col2:
            if "code_module" in pred_df.columns:
                st.subheader("Isolation by Module")
                mod_iso = pred_df.groupby("code_module")["isolation"].mean().sort_values(ascending=False)
                mod_iso.index = mod_iso.index.astype(str)
                st.bar_chart(mod_iso)

        st.markdown("---")
        st.subheader("🧍 Most Isolated Students")
        isolated = pred_df[pred_df["isolation"] > 0.5].sort_values(
            "isolation", ascending=False).head(15)
        if not isolated.empty:
            cols = [c for c in ["student_id", "isolation", "dropout",
                                "burnout", "cara_index", "final_result"] if c in isolated.columns]
            st.dataframe(isolated[cols].style.background_gradient(
                subset=["isolation"], cmap="Blues"), use_container_width=True)
        else:
            st.success("✅ No high isolation signals!")

        st.markdown("---")
        st.subheader("📋 Isolation Signal Meanings")
        st.markdown("""
        | Signal | What It Means |
        |--------|--------------|
        | **Resource diversity drop** | Only accessing same few materials repeatedly |
        | **Engagement gap** | Stopped using LMS well before course end |
        | **Isolation index** | Combined disengagement score |
        | **Social withdrawal score** | Behavioral retreat from academic community |
        | **Late registration combo** | Registered late AND never engaged early |
        """)
    else:
        st.info("Run `python run_all.py` to train isolation model first.")


# ── Tab 6: CARA Index ─────────────────────────────────────────────────────────
with tabs[5]:
    st.subheader("⚡ CARA Risk Index — Unified Student Health Score")
    st.info("""
    **Core Patent Claim:** Dynamic weighted fusion of 6 heterogeneous risk signals
    into a single interpretable student health index (0-100).
    Higher = more at risk.
    """)

    if df is not None and models:
        with st.spinner("Loading CARA index data..."):
            pred_df = get_all_predictions(df, models, scalers, feat_names)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("🔴 Critical (≥70)", (pred_df["cara_index"] >= 70).sum())
        c2.metric("🟠 High (50-70)",
                  ((pred_df["cara_index"] >= 50) & (pred_df["cara_index"] < 70)).sum())
        c3.metric("🟡 Medium (30-50)",
                  ((pred_df["cara_index"] >= 30) & (pred_df["cara_index"] < 50)).sum())
        c4.metric("🟢 Low (<30)", (pred_df["cara_index"] < 30).sum())

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("CARA Index Distribution")
            bins = pd.cut(pred_df["cara_index"], bins=10).value_counts().sort_index()
            bins.index = bins.index.astype(str)
            st.bar_chart(bins)

        with col2:
            st.subheader("Fusion Weights (Patent Claim)")
            weights_df = pd.DataFrame({
                "Signal" : ["Dropout", "Burnout", "Drift",
                            "Confusion", "Isolation", "Placement (inv)"],
                "Weight" : [0.30, 0.22, 0.18, 0.12, 0.12, 0.06],
            }).set_index("Signal")
            st.bar_chart(weights_df)

        st.markdown("---")
        st.subheader("Top 20 Highest CARA Index Students")
        display_cols = [c for c in [
            "student_id", "cara_index", "dropout", "burnout",
            "drift", "confusion", "isolation", "final_result"
        ] if c in pred_df.columns]
        top = pred_df.nlargest(20, "cara_index")[display_cols]
        st.dataframe(
            top.style.background_gradient(subset=["cara_index"], cmap="RdYlGn_r"),
            use_container_width=True)

        # Load fusion weights if available
        fusion_path = os.path.join(MODELS_DIR, "fusion_weights.csv")
        if os.path.exists(fusion_path):
            st.markdown("---")
            st.subheader("📊 Learned Fusion Weights from Model")
            fw = pd.read_csv(fusion_path)
            col_name = "signal" if "signal" in fw.columns else fw.columns[0]
            fw = fw.set_index(col_name)
            fw.index = fw.index.astype(str)
            st.bar_chart(fw)


# ── Tab 7: Model Metrics ──────────────────────────────────────────────────────
with tabs[6]:
    st.subheader("📈 Model Performance Metrics — All 7 Modules")

    for name in ["dropout", "drift", "placement", "burnout",
                 "confusion", "isolation", "fusion"]:
        path = os.path.join(MODELS_DIR, f"{name}_metrics.json")
        if os.path.exists(path):
            with open(path) as f:
                m = json.load(f)
            st.markdown(f"### {name.capitalize()} Model")
            st.json(m)

    st.markdown("---")
    st.subheader("🔍 Feature Importance — All Modules")
    for name in ["dropout", "drift", "placement", "burnout", "confusion", "isolation"]:
        path = os.path.join(MODELS_DIR, f"{name}_feature_importance.csv")
        if os.path.exists(path):
            fi = pd.read_csv(path).head(10)
            st.markdown(f"**{name.capitalize()} — Top 10 Features**")
            fi = fi.set_index("feature")
            fi.index = fi.index.astype(str)
            st.bar_chart(fi["importance"])

    # Evaluation results
    st.markdown("---")
    st.subheader("📊 Evaluation Results (for Paper)")

    baseline_path = os.path.join(
        os.path.dirname(__file__), "..", "data", "evaluation", "baseline_comparison.json")
    if os.path.exists(baseline_path):
        with open(baseline_path) as f:
            bl = json.load(f)
        st.markdown("**Baseline Comparison**")
        bl_df = pd.DataFrame([{
            "Model": r["baseline"],
            "AUC"  : r["best_auc"],
        } for r in bl])
        st.dataframe(bl_df, use_container_width=True)

    timesplit_path = os.path.join(
        os.path.dirname(__file__), "..", "data", "evaluation", "time_split_evaluation.json")
    if os.path.exists(timesplit_path):
        with open(timesplit_path) as f:
            ts = json.load(f)
        st.markdown("**Time-Split Evaluation (Publishable AUCs)**")
        ts_df = pd.DataFrame([{
            "Module": r["module"],
            "AUC (Time-Split)": r["best_auc"],
        } for r in ts])
        st.dataframe(ts_df, use_container_width=True)