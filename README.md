# Financial Fraud Detection & Imbalanced Anomaly Analysis

[![MLOps CI Pipeline](https://github.com/Janakinathverma/Financial-fraud-imbalanced-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/Janakinathverma/Financial-fraud-imbalanced-analysis/actions/workflows/ci.yml)


An end-to-end machine learning and data analysis pipeline investigating fraud detection on heavily imbalanced financial transactions (`~1.13%` positive class rate across 6.36M records). Built with **Python**, **SQLite**, **SQLAlchemy**, **Scikit-learn**, **Plotly**, and **Streamlit**.

## Key Investigations

1. **Baseline vs. Imbalanced/Ensemble Modeling:** Compares unweighted & class-balanced `LogisticRegression` against regularized `RandomForestClassifier` (`class_weight="balanced_subsample"`) and `HistGradientBoostingClassifier` (with balanced `sample_weight`) using **PR-AUC** rather than misleading accuracy or ROC-AUC alone.
2. **Leakage-Free Chronological Splitting:** Stores transactions in SQLite indexed by `step` and partitions data chronologically (`70%` train / `15%` validation / `15%` test) with strict boundary assertions (`max(train.step) <= min(val.step)`).
3. **Cost-Based Decision Threshold Tuning ($\tau$):** Sweeps $\tau \in (0, 1)$ on the validation split to minimize expected operational cost:
   $$\text{Expected Cost}(\tau) = C_{\text{FN}} \cdot \text{FN}(\tau) + C_{\text{FP}} \cdot \text{FP}(\tau)$$
4. **Temporal Drift & Covariate Shift Stress Testing:** Evaluates metric stability across sequential test time windows and synthetic feature shifts (transaction amount inflation and off-hour shifts).

## Dataset Setup (PaySim Mobile Money Ledger)

1. Download the Kaggle dataset **Synthetic Financial Datasets For Fraud Detection (PaySim)** (`PS_20174392719_1491204439457_log.csv`).
2. Save it locally as `data/ledger.csv` (ignored by Git due to file size).
3. *Leakage Note:* Per the dataset specification, post-transaction account balance columns (`oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`) are excluded to prevent target leakage from cancelled fraud transactions.

## How to Run# Financial Fraud Detection & Imbalanced Anomaly Analysis

An end-to-end **MLOps & machine learning pipeline** investigating fraud detection on heavily imbalanced financial transactions (**~0.13% positive class rate** across **6.36M PaySim records**). Built with **Python, SQLite, SQLAlchemy, Scikit-learn, MLflow, FastAPI, Docker, Plotly, Streamlit, Pytest, and GitHub Actions**.

---

## Key Investigations

1. **Baseline vs. Imbalanced / Ensemble Modeling:** Compares unweighted and class-balanced `LogisticRegression` against regularized `RandomForestClassifier` (`class_weight="balanced_subsample"`) and `HistGradientBoostingClassifier` (with balanced `sample_weight`) using **PR-AUC** rather than misleading accuracy or ROC-AUC alone.
2. **Leakage-Free Chronological Splitting:** Stores transactions in SQLite indexed by `step` and partitions data chronologically (**70% train / 15% validation / 15% test**) with strict boundary assertions (`max(train.step) <= min(val.step)`).
3. **Cost-Based Decision Threshold Tuning ($\tau$):** Sweeps $\tau \in (0, 1)$ on the validation split to minimize expected operational cost:
   $$\text{Expected Cost}(\tau) = C_{\text{FN}} \cdot \text{FN}(\tau) + C_{\text{FP}} \cdot \text{FP}(\tau)$$
4. **Temporal Drift & Covariate Shift Stress Testing:** Evaluates metric stability across sequential test time windows, synthetic feature shifts (amount inflation and off-hour shifts), and **PSI (Population Stability Index)** monitoring.

---

## MLOps & Performance Optimizations

* **Config-Driven Pipeline (`configs/config.yaml`):** Centralizes file paths, split ratios, cost weights ($C_{\text{FN}}, C_{\text{FP}}$), model hyperparameters, MLflow settings, and drift thresholds.
* **Experiment Tracking & Artifacts (MLflow):** Logs parameters, `fit_time_sec`, `predict_time_sec`, `PR-AUC`, `ROC-AUC`, tuned $\tau$, expected cost, models, and CSV reports to a local SQLite backend (`mlflow.db`).
* **Leakage-Free Serving API (FastAPI):** Exposes `GET /health` and `POST /predict` with Pydantic schema validation (`extra="forbid"`) so post-transaction balance columns are rejected at inference time too.
* **Automated Drift Monitoring (`src/monitor.py`):** Computes feature-level PSI (`amount`, `step`) between reference and incoming batches and exits with alert status (`code 2`) when drift exceeds configured thresholds.
* **Pipeline Speedups:**
  * **Prepared Matrix Caching (`artifacts/cache/`):** Caches preprocessed train/val/test matrices keyed by DB metadata and feature list to avoid repeating SQLite reads and transforms.
  * **`float32` / `int8` Downcasting:** Cuts RAM footprint and speeds up preprocessing, fitting, and inference on 6.36M rows.
  * **Vectorized Threshold Sweep:** Uses `np.argsort` + `np.searchsorted` in `src/evalute.py` instead of looping `confusion_matrix` per threshold.
  * **Selective Runs & Early Stopping:** Supports `--skip-existing`, `--skip-shift`, and `HistGradientBoostingClassifier` early stopping.
  * **Zero-Redundant Sorting & UI Caching:** Skips mergesort when SQLite output is already monotonic on `step`, and uses `@st.cache_data` in Streamlit for instant dashboard interactions.
* **Containerization & CI:** Docker Compose runs `api` (8000), `dashboard` (8501), and `mlflow` (5000) together, while `.github/workflows/ci.yml` runs `ruff`, `pytest`, and a Docker build check on every push/PR.

---

## Project Structure

```text
Financial-fraud-imbalanced-analysis/
├── .github/workflows/ci.yml    # GitHub Actions CI (lint, test, Docker build)
├── artifacts/
│   ├── cache/                  # Cached float32 prepared matrices (gitignored)
│   ├── models/                 # Trained joblib models & preprocessor
│   ├── predictions/            # Saved val/test probabilities & test_df
│   └── reports/                # model_comparison, temporal_drift, drift_psi, error_samples
├── configs/config.yaml         # Centralized pipeline & MLOps config
├── data/                       # ledger.csv & SQLite DB (gitignored)
├── sql/schema.py               # SQLAlchemy schema & engine helper
├── src/
│   ├── api.py                  # FastAPI serving (/health, /predict)
│   ├── app.py                  # Cached Streamlit + Plotly explorer + Live API tab
│   ├── evalute.py              # Vectorized threshold tuning, drift, shift & MLflow logging
│   ├── monitor.py              # PSI drift monitoring script
│   ├── preprocess.py           # Leakage-free feature engineering & chronological splits
│   └── train.py                # Cached, float32, MLflow-tracked training
├── tests/
│   ├── test_api.py             # FastAPI schema & leakage rejection tests
│   └── test_pipeline.py        # Config, leakage, split & cost-tuning unit tests
├── Dockerfile
├── docker-compose.yml
├── main.py                     # End-to-end CLI entrypoint
└── requirements.txt
```

---

## Dataset Setup (PaySim Mobile Money Ledger)

1. Download the Kaggle dataset **Synthetic Financial Datasets For Fraud Detection (PaySim)** (`PS_20174392719_1491204439457_log.csv`).
2. Save it locally as `data/ledger.csv` (ignored by Git due to file size).
3. **Leakage Note:** Per the dataset specification, post-transaction account balance columns (`oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`) are excluded to prevent target leakage from cancelled fraud transactions.

---

## How to Run

### 1. Local Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Pipeline
```bash
# Full pipeline (CSV -> SQLite ingestion, MLflow training, evaluation, drift reports)
python -m main

# Re-run training/evaluation without reloading SQLite
python -m main --skip-load

# Fast re-run (uses cache, skips existing models & shift stress test, runs PSI monitor)
python -m main --skip-load --skip-existing --skip-shift --run-monitor

# Fresh uncached run with Streamlit dashboard
python -m main --skip-load --no-cache --run-monitor --launch-app
```

### 3. Individual MLOps Services
```bash
# Launch MLflow Tracking UI (http://localhost:5000)
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# Run PSI Drift Monitoring standalone
python -m src.monitor

# Launch FastAPI server (http://localhost:8000/docs)
uvicorn src.api:app --host 0.0.0.0 --port 8000

# Launch Streamlit explorer (http://localhost:8501)
streamlit run src/app.py
```

### 4. Run Full Stack with Docker Compose
```bash
touch mlflow.db && mkdir -p mlruns
docker compose up --build
```
* **FastAPI Docs:** `http://localhost:8000/docs`
* **Streamlit Dashboard:** `http://localhost:8501`
* **MLflow UI:** `http://localhost:5000`

### 5. Linting & Tests
```bash
ruff check src/ tests/ main.py
pytest tests/ -v
```

---

## Initial Baseline Results (Raw Amount + Transaction Type)

| Model | Val PR-AUC | Tuned τ | Test PR-AUC | Test ROC-AUC | Test Precision | Test Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hist_gb_weighted` | 0.1552 | 0.99 | 0.2678 | 0.9221 | 0.9747 | 0.1729 |
| `random_forest_balanced` | 0.1368 | 0.98 | 0.2401 | 0.9118 | 0.9861 | 0.1417 |
| `logreg_balanced` | 0.0043 | 0.99 | 0.0993 | 0.9021 | 0.2271 | 0.1133 |
| `logreg_unweighted` | 0.0033 | 0.12 | 0.0581 | 0.8934 | 0.0000 | 0.0000 |

**Takeaway:** Although `logreg_unweighted` achieved `0.8934` ROC-AUC, its PR-AUC was `0.0581` and it missed **100% of test fraud cases** (`FN = 4008`), demonstrating why PR-AUC and cost-aware threshold tuning are essential on heavily imbalanced ledgers.


```bash
# 1. Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run full pipeline (CSV -> SQLite ingestion, training, threshold tuning, drift reports)
python -m main

# 3. Re-run training/evaluation without reloading SQLite
python -m main --skip-load

# 4. Launch interactive Streamlit + Plotly explorer
streamlit run src/app.py
```

## Initial Baseline Results (Raw Amount + Transaction Type)

| Model | Val PR-AUC | Tuned τ | Test PR-AUC | Test ROC-AUC | Test Precision | Test Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hist_gb_weighted | 0.1552 | 0.99 | 0.2678 | 0.9221 | 0.9747 | 0.1729 |
| random_forest_balanced | 0.1368 | 0.98 | 0.2401 | 0.9118 | 0.9861 | 0.1417 |
| logreg_balanced | 0.0043 | 0.99 | 0.0993 | 0.9021 | 0.2271 | 0.1133 |
| logreg_unweighted | 0.0033 | 0.12 | 0.0581 | 0.8934 | 0.0000 | 0.0000 |

**Takeaway:** Although `logreg_unweighted` achieved 0.8934 ROC-AUC, its PR-AUC was 0.0581 and it missed 100% of test fraud cases (`FN = 4008`), demonstrating why PR-AUC and cost-aware threshold tuning are essential on heavily imbalanced ledgers.
