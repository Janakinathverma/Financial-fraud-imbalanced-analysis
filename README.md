
# Financial Fraud Detection & Imbalanced Anomaly Analysis

An end-to-end machine learning and data analysis pipeline investigating fraud detection on heavily imbalanced financial transactions (`~0.13%` positive class rate across 6.36M records). Built with **Python**, **SQLite**, **SQLAlchemy**, **Scikit-learn**, **Plotly**, and **Streamlit**.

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

## How to Run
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

Initial Baseline Results (Raw amount + tx_type)ModelVal PR-AUCTuned τTest PR-AUCTest ROC-AUCTest PrecisionTest Recallhist_gb_weighted0.15520.990.26780.92210.97470.1729random_forest_balanced0.13680.980.24010.91180.98610.1417logreg_balanced0.00430.990.09930.90210.22710.1133logreg_unweighted0.00330.120.05810.89340.00000.0000

Takeaway: Although logreg_unweighted achieved 0.8934 ROC-AUC, its PR-AUC was 0.0581 and it missed 100% of test fraud cases (FN = 4008), demonstrating why PR-AUC and cost-aware threshold tuning are essential on heavily imbalanced ledgers.
