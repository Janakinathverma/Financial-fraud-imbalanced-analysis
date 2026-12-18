from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import httpx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.evalute import (
    evaluate_at_threshold,
    evaluate_temporal_drift,
    extract_error_samples,
    find_best_threshold_by_cost,
    get_pr_curve_points,
)

st.set_page_config(
    page_title="Financial Fraud & Imbalanced Anomaly Explorer",
    layout="wide",
)

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PREDS_DIR = ARTIFACTS_DIR / "predictions"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")


@st.cache_data(show_spinner=False)
def load_artifacts() -> tuple[dict, np.ndarray, np.ndarray, pd.DataFrame]:
    with open(ARTIFACTS_DIR / "run_metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)
    y_val = np.load(PREDS_DIR / "y_val.npy")
    y_test = np.load(PREDS_DIR / "y_test.npy")
    test_df = pd.read_pickle(PREDS_DIR / "test_df.pkl")
    return metadata, y_val, y_test, test_df


@st.cache_data(show_spinner=False)
def load_model_probs(model_name: str) -> tuple[np.ndarray, np.ndarray]:
    val_probs = np.load(PREDS_DIR / f"{model_name}_val_probs.npy")
    test_probs = np.load(PREDS_DIR / f"{model_name}_test_probs.npy")
    return val_probs, test_probs


@st.cache_data(show_spinner=False)
def load_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_data(show_spinner=False)
def cached_threshold_sweep(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    cost_fn: float,
    cost_fp: float,
) -> dict:
    return find_best_threshold_by_cost(y_val, val_probs, cost_fn=cost_fn, cost_fp=cost_fp)


@st.cache_data(show_spinner=False)
def cached_pr_curve(y_test: np.ndarray, test_probs: np.ndarray) -> pd.DataFrame:
    return get_pr_curve_points(y_test, test_probs)


st.title("Financial Fraud Detection & Imbalanced Anomaly Analysis")
st.caption(
    "Evaluate PR-AUC, cost-tuned decision thresholds (tau), step-window & PSI drift, "
    "test error cases, and live FastAPI inference."
)

if not (ARTIFACTS_DIR / "run_metadata.json").exists():
    st.warning("Artifacts not found yet. Run `python -m src.train` first.")
    st.stop()

metadata, y_val, y_test, test_df = load_artifacts()
models = metadata["models"]

with st.sidebar:
    st.header("Model & Cost Controls")
    selected_model = st.selectbox("Select Model", options=models)
    cost_fn = st.number_input(
        "False Negative Cost (C_FN)", min_value=1.0, max_value=1000.0, value=10.0, step=1.0
    )
    cost_fp = st.number_input(
        "False Positive Cost (C_FP)", min_value=0.1, max_value=100.0, value=1.0, step=0.5
    )

    val_probs, test_probs = load_model_probs(selected_model)
    tuned = cached_threshold_sweep(y_val, val_probs, cost_fn=cost_fn, cost_fp=cost_fp)
    default_tau = float(np.clip(round(tuned["best_threshold"], 2), 0.01, 0.99))

    threshold = st.slider(
        "Decision Threshold (tau)",
        min_value=0.01,
        max_value=0.99,
        value=default_tau,
        step=0.01,
    )
    st.caption(f"Val cost-optimal tau: `{tuned['best_threshold']:.2f}`")

    if st.button("Clear Cache & Reload", width="stretch"):
        st.cache_data.clear()
        st.rerun()

test_metrics = evaluate_at_threshold(
    y_test, test_probs, threshold=threshold, cost_fn=cost_fn, cost_fp=cost_fp
)

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Test PR-AUC", f"{test_metrics['pr_auc']:.4f}")
col2.metric("Precision", f"{test_metrics['precision']:.4f}")
col3.metric("Recall", f"{test_metrics['recall']:.4f}")
col4.metric("Alert Rate", f"{test_metrics['alert_rate'] * 100:.2f}%")
col5.metric("Expected Cost", f"{test_metrics['expected_cost']:.1f}")

tab_overview, tab_threshold, tab_drift, tab_errors, tab_api = st.tabs(
    [
        "Model Comparison",
        "Threshold & PR Curve",
        "Temporal & PSI Drift",
        "Error Inspection",
        "Live API Inference",
    ]
)

with tab_overview:
    if "total_pipeline_sec" in metadata:
        st.subheader("MLOps Pipeline Speed Snapshot")
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Pipeline Time", f"{metadata['total_pipeline_sec']:.2f} s")
        m2.metric("Data Load & Preprocess", f"{metadata.get('data_load_preprocess_sec', 0.0):.2f} s")
        m3.metric("Cache Hit", "Yes" if metadata.get("cache_hit") else "No")

        timings = metadata.get("model_timings")
        if timings:
            timing_df = (
                pd.DataFrame.from_dict(timings, orient="index")
                .reset_index()
                .rename(columns={"index": "model"})
            )
            st.dataframe(timing_df, width="stretch")

    st.subheader("Saved Model Summary (Test Split)")
    summary_path = REPORTS_DIR / "model_comparison.csv"
    if summary_path.exists():
        summary_df = load_csv(str(summary_path))
        st.dataframe(summary_df, width="stretch")

        st.subheader("Model Ranking Comparison (PR-AUC vs. ROC-AUC)")
        fig_models = px.bar(
            summary_df.melt(
                id_vars="model",
                value_vars=["test_pr_auc", "test_roc_auc"],
                var_name="metric",
                value_name="score",
            ),
            x="model",
            y="score",
            color="metric",
            barmode="group",
            text_auto=".3f",
        )
        fig_models.update_layout(yaxis_range=[0, 1.05])
        st.plotly_chart(fig_models, width="stretch")
    else:
        st.info("Run `python -m main --skip-load --skip-train` to generate `reports/model_comparison.csv`.")

    st.subheader("Fraud Rate & Mean Predicted Probability by Transaction Type")
    if "tx_type" in test_df.columns:
        tx_summary = (
            test_df.assign(y_true=y_test, fraud_prob=test_probs)
            .groupby("tx_type", as_index=False)
            .agg(
                transactions=("y_true", "count"),
                actual_fraud_rate=("y_true", "mean"),
                mean_pred_prob=("fraud_prob", "mean"),
            )
        )
        fig_tx = px.bar(
            tx_summary.melt(
                id_vars="tx_type",
                value_vars=["actual_fraud_rate", "mean_pred_prob"],
                var_name="rate_type",
                value_name="rate",
            ),
            x="tx_type",
            y="rate",
            color="rate_type",
            barmode="group",
            text_auto=".4f",
        )
        st.plotly_chart(fig_tx, width="stretch")

with tab_threshold:
    pr_df = cached_pr_curve(y_test, test_probs)
    sweep_df = tuned["sweep_df"]

    left_col, right_col = st.columns(2)
    with left_col:
        fig_pr = px.line(pr_df, x="recall", y="precision", title="Test Precision-Recall Curve")
        st.plotly_chart(fig_pr, width="stretch")

    with right_col:
        fig_cost = go.Figure()
        fig_cost.add_trace(
            go.Scatter(
                x=sweep_df["threshold"],
                y=sweep_df["expected_cost"],
                mode="lines",
                name="Expected Cost (Val)",
            )
        )
        fig_cost.add_vline(x=threshold, line_dash="dash", annotation_text=f"tau={threshold:.2f}")
        fig_cost.update_layout(
            title="Expected Cost vs. Threshold (Validation Sweep)",
            xaxis_title="Threshold (tau)",
            yaxis_title="Expected Cost",
        )
        st.plotly_chart(fig_cost, width="stretch")

    st.subheader("Confusion Matrix at Selected Threshold (Test Split)")
    cm_df = pd.DataFrame(
        [[test_metrics["tn"], test_metrics["fp"]], [test_metrics["fn"], test_metrics["tp"]]],
        index=["Actual Legit (0)", "Actual Fraud (1)"],
        columns=["Pred Legit (0)", "Pred Fraud (1)"],
    )
    st.dataframe(cm_df, width="stretch")

with tab_drift:
    n_win = st.slider("Number of Chronological Test Windows", min_value=2, max_value=6, value=3)
    drift_df = evaluate_temporal_drift(test_df, y_test, test_probs, threshold=threshold, n_windows=n_win)
    st.dataframe(drift_df, width="stretch")

    fig_drift = px.line(
        drift_df,
        x="window",
        y=["pr_auc", "precision", "recall", "fraud_rate"],
        markers=True,
        title="Metric Stability Across Chronological Test Windows",
    )
    st.plotly_chart(fig_drift, width="stretch")

    st.subheader("Population Stability Index (PSI) Drift Report")
    psi_path = REPORTS_DIR / "drift_psi_report.csv"
    if psi_path.exists():
        st.dataframe(load_csv(str(psi_path)), width="stretch")
    else:
        st.info("Run `python -m src.monitor` to generate `artifacts/reports/drift_psi_report.csv`.")

with tab_errors:
    error_filter = st.selectbox(
        "Filter Error Type", options=["All Errors", "False Positive", "False Negative"]
    )
    errors_df = extract_error_samples(test_df, y_test, test_probs, threshold=threshold, limit=100)
    if error_filter != "All Errors" and not errors_df.empty:
        errors_df = errors_df[errors_df["error_type"] == error_filter]
    st.dataframe(errors_df, width="stretch")

with tab_api:
    st.subheader("Live Prediction via FastAPI")
    st.caption(f"Target API: `{API_URL}`")

    if st.button("Check API Health"):
        try:
            resp = httpx.get(f"{API_URL}/health", timeout=5.0)
            st.json(resp.json())
        except (httpx.HTTPError, ValueError) as exc:
            st.error(f"Could not reach API at {API_URL}: {exc}")

    with st.form("predict_form"):
        tx_step = st.number_input("Step (hour)", min_value=0, value=42, step=1)
        tx_type = st.selectbox(
            "Transaction Type", options=["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
        )
        tx_amount = st.number_input("Amount", min_value=0.0, value=15000.50, step=100.0)
        submitted = st.form_submit_button("Predict Fraud")

    if submitted:
        payload = {"step": int(tx_step), "type": tx_type, "amount": float(tx_amount)}
        try:
            resp = httpx.post(f"{API_URL}/predict", json=payload, timeout=10.0)
            if resp.status_code == 200:
                st.success("Prediction received")
                st.json(resp.json())
            else:
                st.warning(f"API returned {resp.status_code}: {resp.text}")
        except httpx.HTTPError as exc:
            st.error(f"Prediction request failed: {exc}")
