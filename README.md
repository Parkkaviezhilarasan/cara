# 🎓 CARA — Cognitive & Academic Real-time Advisor

> Real-time ML system for college student risk prediction  
> **Research / Patent Project — Phase 1**

---

## 📁 Project Structure

```
CARA/
├── data/
│   ├── download_data.py       # Download OULAD or generate synthetic data
│   ├── raw/                   # Raw CSVs (auto-created)
│   ├── processed/             # Merged master dataset
│   └── features/              # Scaled feature arrays per model
├── preprocessing/
│   └── preprocess.py          # Merge + clean all OULAD tables
├── features/
│   └── feature_engineering.py # Build feature matrices for all models
├── models/
│   ├── train_dropout.py       # Dropout Prediction (AUC ~88%)
│   ├── train_drift.py         # Academic Drift Detector (AUC ~85%)
│   ├── train_placement.py     # Placement Radar (AUC ~90%)
│   └── saved/                 # Trained model files (auto-created)
├── api/
│   └── main.py                # FastAPI real-time inference
├── dashboard/
│   └── app.py                 # Streamlit monitoring dashboard
├── run_all.py                 # ← RUN THIS FIRST
└── requirements.txt
```

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run entire pipeline (one command)
python run_all.py

# 3. Start dashboard
streamlit run dashboard/app.py

# 4. Start API (optional)
uvicorn api.main:app --reload
```

---

## 📊 Phase 1 Modules

| Module | Method | Expected AUC | Status |
|--------|--------|-------------|--------|
| Dropout Prediction | XGBoost + RF Ensemble | 85–92% | ✅ Phase 1 |
| Academic Drift Detector | RF + Isolation Forest | 83–88% | ✅ Phase 1 |
| Placement Radar | XGBoost | 88–94% | ✅ Phase 1 |
| Burnout Predictor | LSTM + Survey fusion | 70–78% | 🔜 Phase 2 |
| Confusion Heatmap | NLP + Eye tracking | 75–85% | 🔜 Phase 2 |
| Social Isolation Warning | Graph + WiFi signals | 68–75% | 🔜 Phase 3 |

---

## 🗄️ Dataset

- **Primary:** OULAD (Open University Learning Analytics Dataset)
  - 32,593 students, 10 modules, 4 semesters
  - Download: https://analyse.kmi.open.ac.uk/open_dataset
- **Fallback:** Synthetic data auto-generated if download fails

---

## 🌐 API Endpoints

```
GET  /              → Service info
GET  /health        → Model status
POST /predict       → All 3 models at once
POST /predict/dropout
POST /predict/drift
POST /predict/placement
GET  /metrics       → Training metrics
```

---

## 📜 Patent Claims (Novel Contributions)

1. **Per-student living baseline modeling** — drift detection relative to individual history, not population
2. **Cross-signal fusion architecture** — academic + behavioral + registration signals in one inference pass
3. **Intervention timing optimizer** — decides when to alert, not just what risk score is
4. **Unsupervised drift via Isolation Forest** — no labels needed for real-time campus deployment

---

## 📅 Timeline

| Week | Focus |
|------|-------|
| Week 1 (Now) | Phase 1: Dropout + Drift + Placement |
| Week 2 | Phase 2: Burnout + Confusion Heatmap |
| Week 3 | Phase 3: Cross-signal fusion + Social Isolation |
| Week 4 | Paper writing + Patent draft |
