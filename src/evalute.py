from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def find_best_threshold_by_cost(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    cost_fn: float = 10.0,
    cost_fp: float = 1.0,
    thresholds: np.ndarray | None = None,
) -> dict[str, Any]:
    """Find threshold tau in (0, 1) minimizing C_FN * FN + C_FP * FP on validation data."""
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)

    records: list[dict[str, float]] = []
    for tau in thresholds:
        preds = (y_probs >= tau).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
        expected_cost = cost_fn * fn + cost_fp * fp
        precision = precision_score(y_true, preds, zero_division=0)
        recall = recall_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)
        alert_rate = float(np.mean(preds))

        records.append(
            {
                "threshold": float(tau),
                "expected_cost": float(expected_cost),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "alert_rate": alert_rate,
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
            }
        )

    sweep_df = pd.DataFrame(records)
    best_idx = int(sweep_df["expected_cost"].idxmin())
    best_row = sweep_df.iloc[best_idx].to_dict()

    return {
        "best_threshold": float(best_row["threshold"]),
        "best_metrics": best_row,
        "sweep_df": sweep_df,
    }


def evaluate_at_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float,
    cost_fn: float = 10.0,
    cost_fp: float = 1.0,
) -> dict[str, Any]:
    """Compute ranking and fixed-threshold metrics on a split (e.g., held-out test)."""
    preds = (y_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()

    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true, y_probs)),
        "roc_auc": float(roc_auc_score(y_true, y_probs)) if len(np.unique(y_true)) > 1 else np.nan,
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "alert_rate": float(np.mean(preds)),
        "expected_cost": float(cost_fn * fn + cost_fp * fp),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def evaluate_temporal_drift(
    test_df: pd.DataFrame,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    threshold: float,
    n_windows: int = 3,
) -> pd.DataFrame:
    """Slice test transactions chronologically into windows using step to track drift stability."""
    eval_df = test_df.copy().reset_index(drop=True)
    eval_df["y_true"] = y_test
    eval_df["fraud_prob"] = test_probs
    eval_df["pred_fraud"] = (test_probs >= threshold).astype(int)
    eval_df["window"] = pd.qcut(
        eval_df.index,
        q=n_windows,
        labels=[f"Window_{i + 1}" for i in range(n_windows)],
    )

    rows: list[dict[str, Any]] = []
    for win, grp in eval_df.groupby("window", observed=False):
        y_w = grp["y_true"].to_numpy(dtype=int)
        p_w = grp["fraud_prob"].to_numpy(dtype=float)
        rows.append(
            {
                "window": str(win),
                "start_step": int(grp["step"].min()) if len(grp) and "step" in grp.columns else 0,
                "end_step": int(grp["step"].max()) if len(grp) and "step" in grp.columns else 0,
                "n_rows": int(len(grp)),
                "fraud_rate": float(np.mean(y_w)) if len(y_w) else 0.0,
                "mean_pred_prob": float(np.mean(p_w)) if len(p_w) else 0.0,
                "pr_auc": float(average_precision_score(y_w, p_w)) if np.sum(y_w) > 0 else np.nan,
                "precision": float(precision_score(y_w, grp["pred_fraud"], zero_division=0)),
                "recall": float(recall_score(y_w, grp["pred_fraud"], zero_division=0)),
                "alert_rate": float(np.mean(grp["pred_fraud"])),
            }
        )

    return pd.DataFrame(rows)


def evaluate_feature_shift(
    model_estimator: Any,
    preprocessor: Any,
    test_df: pd.DataFrame,
    y_test: np.ndarray,
    threshold: float,
    cost_fn: float = 10.0,
    cost_fp: float = 1.0,
) -> pd.DataFrame:
    """Stress-test a trained model under synthetic covariate shifts on test transactions."""
    from src.preprocess import add_domain_features

    scenarios: dict[str, pd.DataFrame] = {
        "baseline_unshifted": test_df.copy(),
        "amount_inflation_1_5x": test_df.assign(amount=test_df["amount"] * 1.5),
        "amount_shock_2_5x": test_df.assign(amount=test_df["amount"] * 2.5),
        "night_hours_shift": test_df.assign(step=(test_df["step"] // 24) * 24 + 2),
    }

    rows: list[dict[str, Any]] = []
    for scenario_name, shifted_df in scenarios.items():
        enriched_df = add_domain_features(shifted_df)
        X_shifted = preprocessor.transform(enriched_df)
        probs = model_estimator.predict_proba(X_shifted)[:, 1]
        metrics = evaluate_at_threshold(
            y_true=y_test,
            y_probs=probs,
            threshold=threshold,
            cost_fn=cost_fn,
            cost_fp=cost_fp,
        )
        rows.append(
            {
                "scenario": scenario_name,
                "pr_auc": metrics["pr_auc"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "alert_rate": metrics["alert_rate"],
                "expected_cost": metrics["expected_cost"],
            }
        )

    return pd.DataFrame(rows)


def extract_error_samples(
    test_df: pd.DataFrame,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    threshold: float,
    limit: int = 50,
) -> pd.DataFrame:
    """Return false positives and false negatives on test data for error inspection."""
    err_df = test_df.copy().reset_index(drop=True)
    err_df["y_true"] = y_test
    err_df["fraud_prob"] = test_probs
    err_df["pred_fraud"] = (test_probs >= threshold).astype(int)

    is_fp = (err_df["y_true"] == 0) & (err_df["pred_fraud"] == 1)
    is_fn = (err_df["y_true"] == 1) & (err_df["pred_fraud"] == 0)
    err_df["error_type"] = np.where(is_fp, "False Positive", np.where(is_fn, "False Negative", "Correct"))

    errors_only = err_df[err_df["error_type"] != "Correct"].copy()
    errors_only["abs_prob_margin"] = (errors_only["fraud_prob"] - threshold).abs()
    return (
        errors_only.sort_values("abs_prob_margin", ascending=False)
        .head(limit)
        .drop(columns=["abs_prob_margin"])
    )


def get_pr_curve_points(y_true: np.ndarray, y_probs: np.ndarray) -> pd.DataFrame:
    """Return precision, recall, and threshold arrays for Plotly visualization."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_probs)
    padded_thresholds = np.append(thresholds, 1.0)
    return pd.DataFrame(
        {
            "recall": recall,
            "precision": precision,
            "threshold": padded_thresholds,
        }
    )


def run_evaluation(
    artifacts_dir: str = "artifacts",
    cost_fn: float = 10.0,
    cost_fp: float = 1.0,
    n_drift_windows: int = 3,
) -> dict[str, Any]:
    """Load saved predictions, tune threshold on val, and evaluate on test, drift, and shifts."""
    art_path = Path(artifacts_dir)
    models_dir = art_path / "models"
    preds_dir = art_path / "predictions"
    reports_dir = art_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    with open(art_path / "run_metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)

    y_val = np.load(preds_dir / "y_val.npy")
    y_test = np.load(preds_dir / "y_test.npy")
    test_df = pd.read_pickle(preds_dir / "test_df.pkl")

    preprocessor_path = models_dir / "preprocessor.joblib"
    preprocessor = joblib.load(preprocessor_path) if preprocessor_path.exists() else None

    summary_rows: list[dict[str, Any]] = []
    drift_frames: list[pd.DataFrame] = []
    error_frames: list[pd.DataFrame] = []
    shift_frames: list[pd.DataFrame] = []

    for model_name in metadata["models"]:
        val_probs = np.load(preds_dir / f"{model_name}_val_probs.npy")
        test_probs = np.load(preds_dir / f"{model_name}_test_probs.npy")

        val_pr_auc = float(average_precision_score(y_val, val_probs))
        tuned = find_best_threshold_by_cost(
            y_true=y_val,
            y_probs=val_probs,
            cost_fn=cost_fn,
            cost_fp=cost_fp,
        )
        best_tau = tuned["best_threshold"]
        test_metrics = evaluate_at_threshold(
            y_true=y_test,
            y_probs=test_probs,
            threshold=best_tau,
            cost_fn=cost_fn,
            cost_fp=cost_fp,
        )

        summary_rows.append(
            {
                "model": model_name,
                "val_pr_auc": val_pr_auc,
                "tuned_threshold_tau": best_tau,
                "test_pr_auc": test_metrics["pr_auc"],
                "test_roc_auc": test_metrics["roc_auc"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "test_alert_rate": test_metrics["alert_rate"],
                "test_expected_cost": test_metrics["expected_cost"],
                "test_fp": test_metrics["fp"],
                "test_fn": test_metrics["fn"],
            }
        )

        drift_df = evaluate_temporal_drift(
            test_df=test_df,
            y_test=y_test,
            test_probs=test_probs,
            threshold=best_tau,
            n_windows=n_drift_windows,
        )
        drift_df.insert(0, "model", model_name)
        drift_frames.append(drift_df)

        err_df = extract_error_samples(
            test_df=test_df,
            y_test=y_test,
            test_probs=test_probs,
            threshold=best_tau,
            limit=25,
        )
        err_df.insert(0, "model", model_name)
        error_frames.append(err_df)

        model_path = models_dir / f"{model_name}.joblib"
        if preprocessor is not None and model_path.exists():
            estimator = joblib.load(model_path)
            shift_df = evaluate_feature_shift(
                model_estimator=estimator,
                preprocessor=preprocessor,
                test_df=test_df,
                y_test=y_test,
                threshold=best_tau,
                cost_fn=cost_fn,
                cost_fp=cost_fp,
            )
            shift_df.insert(0, "model", model_name)
            shift_frames.append(shift_df)

    summary_df = pd.DataFrame(summary_rows).sort_values("test_pr_auc", ascending=False)
    drift_all_df = pd.concat(drift_frames, ignore_index=True) if drift_frames else pd.DataFrame()
    errors_all_df = pd.concat(error_frames, ignore_index=True) if error_frames else pd.DataFrame()
    shift_all_df = pd.concat(shift_frames, ignore_index=True) if shift_frames else pd.DataFrame()

    summary_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    drift_all_df.to_csv(reports_dir / "temporal_drift.csv", index=False)
    errors_all_df.to_csv(reports_dir / "error_samples.csv", index=False)
    if not shift_all_df.empty:
        shift_all_df.to_csv(reports_dir / "feature_shift.csv", index=False)

    return {
        "summary_df": summary_df,
        "drift_df": drift_all_df,
        "errors_df": errors_all_df,
        "shift_df": shift_all_df,
    }


if __name__ == "__main__":
    results = run_evaluation()
    print(results["summary_df"].to_string(index=False))