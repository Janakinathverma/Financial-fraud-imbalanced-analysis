from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

DEFAULT_CONFIG_PATH = Path("configs/config.yaml")


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    path = Path(config_path)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def _binary_confusion_counts(
    y_true: np.ndarray,
    preds: np.ndarray,
) -> tuple[int, int, int, int]:
    """Fast vectorized (tn, fp, fn, tp) without sklearn confusion_matrix overhead."""
    y_t = y_true.astype(np.bool_, copy=False)
    y_p = preds.astype(np.bool_, copy=False)

    tp = int(np.sum(y_t & y_p))
    fp = int(np.sum(~y_t & y_p))
    fn = int(np.sum(y_t & ~y_p))
    tn = int(len(y_t) - tp - fp - fn)
    return tn, fp, fn, tp


def find_best_threshold_by_cost(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    cost_fn: float = 10.0,
    cost_fp: float = 1.0,
    thresholds: np.ndarray | None = None,
) -> dict[str, Any]:
    """Vectorized threshold sweep in (0, 1) minimizing C_FN * FN + C_FP * FP on val data."""
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)

    y_true_arr = np.asarray(y_true, dtype=np.int8)
    y_probs_arr = np.asarray(y_probs, dtype=np.float32)
    thresholds_arr = np.asarray(thresholds, dtype=np.float32)

    n = len(y_true_arr)
    order = np.argsort(y_probs_arr, kind="mergesort")
    probs_sorted = y_probs_arr[order]
    y_sorted = y_true_arr[order]

    total_pos = int(y_sorted.sum())
    total_neg = n - total_pos
    cum_pos = np.concatenate(([0], np.cumsum(y_sorted, dtype=np.int64)))

    # Index of first element >= tau; elements before idx are predicted 0
    idx = np.searchsorted(probs_sorted, thresholds_arr, side="left")
    fn = cum_pos[idx]
    tn = idx - fn
    tp = total_pos - fn
    fp = total_neg - tn

    expected_cost = cost_fn * fn + cost_fp * fp
    denom_prec = tp + fp
    precision = np.divide(tp, denom_prec, out=np.zeros_like(tp, dtype=float), where=denom_prec > 0)
    recall = np.divide(
        tp,
        np.full_like(tp, total_pos),
        out=np.zeros_like(tp, dtype=float),
        where=total_pos > 0,
    )
    denom_f1 = precision + recall
    f1 = np.divide(
        2.0 * precision * recall,
        denom_f1,
        out=np.zeros_like(denom_f1, dtype=float),
        where=denom_f1 > 0,
    )
    alert_rate = (tp + fp) / max(n, 1)

    sweep_df = pd.DataFrame(
        {
            "threshold": thresholds_arr.astype(float),
            "expected_cost": expected_cost.astype(float),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "alert_rate": alert_rate,
            "tp": tp.astype(int),
            "fp": fp.astype(int),
            "fn": fn.astype(int),
            "tn": tn.astype(int),
        }
    )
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
    y_true_arr = np.asarray(y_true, dtype=np.int8)
    y_probs_arr = np.asarray(y_probs, dtype=np.float32)
    preds = y_probs_arr >= threshold

    tn, fp, fn, tp = _binary_confusion_counts(y_true_arr, preds)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true_arr, y_probs_arr)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_probs_arr))
        if np.any(y_true_arr == 0) and np.any(y_true_arr == 1)
        else np.nan,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "alert_rate": float((tp + fp) / max(len(y_true_arr), 1)),
        "expected_cost": float(cost_fn * fn + cost_fp * fp),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def evaluate_temporal_drift(
    test_df: pd.DataFrame,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    threshold: float,
    n_windows: int = 3,
) -> pd.DataFrame:
    """Slice test transactions chronologically into windows using step to track drift stability."""
    n = len(test_df)
    window_edges = np.linspace(0, n, n_windows + 1, dtype=int)
    step_arr = test_df["step"].to_numpy() if "step" in test_df.columns else None
    y_arr = np.asarray(y_test, dtype=np.int8)
    p_arr = np.asarray(test_probs, dtype=np.float32)
    pred_arr = p_arr >= threshold

    rows: list[dict[str, Any]] = []
    for i in range(n_windows):
        start, end = window_edges[i], window_edges[i + 1]
        y_w = y_arr[start:end]
        p_w = p_arr[start:end]
        pr_w = pred_arr[start:end]
        tn, fp, fn, tp = _binary_confusion_counts(y_w, pr_w)

        rows.append(
            {
                "window": f"Window_{i + 1}",
                "start_step": int(step_arr[start:end].min())
                if step_arr is not None and len(y_w)
                else 0,
                "end_step": int(step_arr[start:end].max())
                if step_arr is not None and len(y_w)
                else 0,
                "n_rows": len(y_w),
                "fraud_rate": float(np.mean(y_w)) if len(y_w) else 0.0,
                "mean_pred_prob": float(np.mean(p_w)) if len(p_w) else 0.0,
                "pr_auc": float(average_precision_score(y_w, p_w)) if np.any(y_w == 1) else np.nan,
                "precision": float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0,
                "recall": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
                "alert_rate": float((tp + fp) / max(len(y_w), 1)),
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
        "baseline_unshifted": test_df,
        "amount_inflation_1_5x": test_df.assign(amount=test_df["amount"] * 1.5),
        "amount_shock_2_5x": test_df.assign(amount=test_df["amount"] * 2.5),
        "night_hours_shift": test_df.assign(step=(test_df["step"] // 24) * 24 + 2),
    }

    rows: list[dict[str, Any]] = []
    for scenario_name, shifted_df in scenarios.items():
        enriched_df = add_domain_features(shifted_df)
        X_shifted = np.asarray(preprocessor.transform(enriched_df), dtype=np.float32)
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
    y_arr = np.asarray(y_test, dtype=np.int8)
    p_arr = np.asarray(test_probs, dtype=np.float32)
    pred_arr = (p_arr >= threshold).astype(np.int8)

    is_fp = (y_arr == 0) & (pred_arr == 1)
    is_fn = (y_arr == 1) & (pred_arr == 0)
    err_mask = is_fp | is_fn

    if not np.any(err_mask):
        return pd.DataFrame()

    # Slice only error rows instead of copying the entire test DataFrame
    errors_only = test_df.iloc[err_mask].copy().reset_index(drop=True)
    errors_only["y_true"] = y_arr[err_mask]
    errors_only["fraud_prob"] = p_arr[err_mask]
    errors_only["pred_fraud"] = pred_arr[err_mask]
    errors_only["error_type"] = np.where(is_fp[err_mask], "False Positive", "False Negative")
    errors_only["abs_prob_margin"] = np.abs(errors_only["fraud_prob"] - threshold)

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
    cost_fn: float | None = None,
    cost_fp: float | None = None,
    n_drift_windows: int = 3,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    skip_shift: bool = False,
) -> dict[str, Any]:
    """Load saved predictions, tune threshold on val, evaluate test/drift/shift, and log to MLflow."""
    start_time = time.perf_counter()
    cfg = load_config(config_path)

    cost_cfg = cfg.get("cost_matrix", {})
    resolved_cost_fn = float(cost_fn if cost_fn is not None else cost_cfg.get("c_fn", 10.0))
    resolved_cost_fp = float(cost_fp if cost_fp is not None else cost_cfg.get("c_fp", 1.0))

    mlflow_cfg = cfg.get("mlflow", {})
    tracking_uri = mlflow_cfg.get("tracking_uri", "sqlite:///mlflow.db")
    experiment_name = mlflow_cfg.get("experiment_name", "paysim-fraud-detection")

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

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="fraud-evaluation-pipeline"):
        mlflow.log_params(
            {
                "cost_fn": resolved_cost_fn,
                "cost_fp": resolved_cost_fp,
                "n_drift_windows": n_drift_windows,
                "skip_shift": skip_shift,
            }
        )

        for model_name in metadata["models"]:
            val_probs = np.load(preds_dir / f"{model_name}_val_probs.npy")
            test_probs = np.load(preds_dir / f"{model_name}_test_probs.npy")

            val_pr_auc = float(average_precision_score(y_val, val_probs))
            tuned = find_best_threshold_by_cost(
                y_true=y_val,
                y_probs=val_probs,
                cost_fn=resolved_cost_fn,
                cost_fp=resolved_cost_fp,
            )
            best_tau = tuned["best_threshold"]
            test_metrics = evaluate_at_threshold(
                y_true=y_test,
                y_probs=test_probs,
                threshold=best_tau,
                cost_fn=resolved_cost_fn,
                cost_fp=resolved_cost_fp,
            )

            with mlflow.start_run(run_name=f"eval_{model_name}", nested=True):
                mlflow.log_metrics(
                    {
                        "val_pr_auc": val_pr_auc,
                        "tuned_threshold_tau": best_tau,
                        "test_pr_auc": test_metrics["pr_auc"],
                        "test_roc_auc": test_metrics["roc_auc"],
                        "test_precision": test_metrics["precision"],
                        "test_recall": test_metrics["recall"],
                        "test_f1": test_metrics["f1"],
                        "test_alert_rate": test_metrics["alert_rate"],
                        "test_expected_cost": test_metrics["expected_cost"],
                    }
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
            if not err_df.empty:
                err_df.insert(0, "model", model_name)
                error_frames.append(err_df)

            model_path = models_dir / f"{model_name}.joblib"
            if not skip_shift and preprocessor is not None and model_path.exists():
                estimator = joblib.load(model_path)
                shift_df = evaluate_feature_shift(
                    model_estimator=estimator,
                    preprocessor=preprocessor,
                    test_df=test_df,
                    y_test=y_test,
                    threshold=best_tau,
                    cost_fn=resolved_cost_fn,
                    cost_fp=resolved_cost_fp,
                )
                shift_df.insert(0, "model", model_name)
                shift_frames.append(shift_df)

        summary_df = pd.DataFrame(summary_rows).sort_values("test_pr_auc", ascending=False)
        drift_all_df = pd.concat(drift_frames, ignore_index=True) if drift_frames else pd.DataFrame()
        errors_all_df = pd.concat(error_frames, ignore_index=True) if error_frames else pd.DataFrame()
        shift_all_df = pd.concat(shift_frames, ignore_index=True) if shift_frames else pd.DataFrame()

        summary_path = reports_dir / "model_comparison.csv"
        drift_path = reports_dir / "temporal_drift.csv"
        errors_path = reports_dir / "error_samples.csv"
        shift_path = reports_dir / "feature_shift.csv"

        summary_df.to_csv(summary_path, index=False)
        drift_all_df.to_csv(drift_path, index=False)
        errors_all_df.to_csv(errors_path, index=False)
        if not shift_all_df.empty:
            shift_all_df.to_csv(shift_path, index=False)
            mlflow.log_artifact(str(shift_path))

        mlflow.log_artifact(str(summary_path))
        mlflow.log_artifact(str(drift_path))
        mlflow.log_artifact(str(errors_path))

        best_row = summary_df.iloc[0].to_dict()
        best_meta_path = art_path / "best_model_metadata.json"
        with open(best_meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "best_model": best_row["model"],
                    "tuned_threshold_tau": float(best_row["tuned_threshold_tau"]),
                    "test_pr_auc": float(best_row["test_pr_auc"]),
                    "test_expected_cost": float(best_row["test_expected_cost"]),
                    "cost_fn": resolved_cost_fn,
                    "cost_fp": resolved_cost_fp,
                },
                f,
                indent=2,
            )
        mlflow.log_artifact(str(best_meta_path))

        eval_time_sec = round(time.perf_counter() - start_time, 3)
        mlflow.log_metric("eval_time_sec", eval_time_sec)
        print(f"[evalute] Finished in {eval_time_sec}s | best_model={best_row['model']}")

    return {
        "summary_df": summary_df,
        "drift_df": drift_all_df,
        "errors_df": errors_all_df,
        "shift_df": shift_all_df,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fraud models with MLOps tracking.")
    parser.add_argument(
        "--skip-shift",
        action="store_true",
        help="Skip synthetic covariate shift stress-testing for faster evaluation.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = run_evaluation(skip_shift=args.skip_shift)
    print(results["summary_df"].to_string(index=False))
