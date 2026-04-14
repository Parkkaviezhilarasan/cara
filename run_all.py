"""
CARA - Master Runner (COMPLETE — Phase 1 + 2 + 3 + Evaluation)
Single command to run entire pipeline end to end.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))


def banner(text):
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60)


def main():
    banner("CARA — Complete Pipeline")
    print("Phase 1 : Dropout | Drift | Placement")
    print("Phase 2 : Burnout | Confusion")
    print("Phase 3 : Isolation | Fusion")
    print("Eval    : Baseline Compare | Time-Split")

    # ── Step 1: Dataset ───────────────────────────────────────
    banner("Step 1/8 — Dataset")
    from data.download_data import download_oulad, generate_synthetic_fallback
    if not download_oulad():
        print("\n🔄 Using synthetic data...")
        generate_synthetic_fallback()

    # ── Step 2: Preprocess ────────────────────────────────────
    banner("Step 2/8 — Preprocessing")
    from preprocessing.preprocess import run as preprocess
    preprocess()

    # ── Step 3: Feature Engineering ───────────────────────────
    banner("Step 3/8 — Feature Engineering (All Phases)")
    from features.feature_engineering import run as engineer
    engineer()

    # ── Step 4: Phase 1 Models ────────────────────────────────
    banner("Step 4/8 — Phase 1 Models")
    print("\n--- Dropout ---")
    from models.train_dropout import run as train_dropout
    train_dropout()
    print("\n--- Drift ---")
    from models.train_drift import run as train_drift
    train_drift()
    print("\n--- Placement ---")
    from models.train_placement import run as train_placement
    train_placement()

    # ── Step 5: Phase 2 Models ────────────────────────────────
    banner("Step 5/8 — Phase 2 Models")
    print("\n--- Burnout ---")
    from models.train_burnout import run as train_burnout
    train_burnout()
    print("\n--- Confusion ---")
    from models.train_confusion import run as train_confusion
    train_confusion()

    # ── Step 6: Phase 3 Models ────────────────────────────────
    banner("Step 6/8 — Phase 3 Models")
    print("\n--- Social Isolation ---")
    from models.train_isolation import run as train_isolation
    train_isolation()
    print("\n--- Cross-Signal Fusion ---")
    from models.train_fusion import run as train_fusion
    train_fusion()

    # ── Step 7: Database Init ─────────────────────────────────
    banner("Step 7/8 — Database Init")
    try:
        from database.db import init_db
        init_db()
    except Exception as e:
        print(f"⚠️  DB init skipped: {e}")

    # ── Step 8: Evaluation ────────────────────────────────────
    banner("Step 8/8 — Evaluation")
    print("\n--- Baseline Comparison ---")
    try:
        from evaluation.baseline_compare import run as baseline
        baseline()
    except Exception as e:
        print(f"⚠️  Baseline compare skipped: {e}")

    print("\n--- Time-Split Evaluation ---")
    try:
        from evaluation.time_split_eval import run as timesplit
        timesplit()
    except Exception as e:
        print(f"⚠️  Time-split eval skipped: {e}")

    # ── Done ──────────────────────────────────────────────────
    banner("✅ CARA Complete Pipeline Done!")
    print("""
Commands:
  📊 Dashboard  : streamlit run dashboard/app.py
  🌐 API        : uvicorn api.main:app --reload
  🔐 Auth test  : python auth/login.py
  🗄️  DB check  : python database/db.py
  🚨 Alert test : python alerts/alert_system.py
  📊 Baseline   : python evaluation/baseline_compare.py
  ⏱️  Time-split : python evaluation/time_split_eval.py
    """)


if __name__ == "__main__":
    main()