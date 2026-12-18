from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

from src.preprocess import (
    ENGINEERED_CATEGORICAL_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    load_transactions_ordered,
    prepare_model_matrices,
    split_chronologically,
)

DEFAULT_CONFIG_PATH = Path("configs/config.yaml")
RANDOM_STATE = 42


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    path = Path(config_path)
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def build_models(
    y_train: np.ndarray,
    cfg: dict[str, Any] | None = None,
    random_state: int = RANDOM_STATE,
) -> dict[str, tuple[Any, np.ndarray | None]]:
    """Create baseline and ensemble models for imbalanced fraud detection."""
    cfg = cfg or {}
    models_cfg = cfg.get("models", {})
    rf_cfg = models_cfg.get("random_forest_params", {})
    hgb_cfg = models_cfg.get("hist_gb_params", {})

    sample_weight_train = compute_sample_weight(
        class_weight="balanced", y=y_train
    ).astype(np.float32)

    all_models: dict[str, tuple[Any, np.ndarray | None]] = {
        "logreg_unweighted": (
            LogisticRegression(max_iter=1000, random_state=random_state),
            None,
        ),
        "logreg_balanced": (
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state,
            ),
            None,
        ),
        "random_forest_balanced": (
            RandomForestClassifier(
                n_estimators=int(rf_cfg.get("n_estimators", 200)),
                max_depth=int(rf_cfg.get("max_depth", 12)),
                min_samples_leaf=int(rf_cfg.get("min_samples_leaf", 5)),
                class_weight=rf_cfg.get("class_weight", "balanced_subsample"),
                max_samples=rf_cfg.get("max_samples", None),
                n_jobs=int(rf_cfg.get("n_jobs", -1)),
                random_state=random_state,
            ),
            None,
        ),
        "hist_gb_weighted": (
            HistGradientBoostingClassifier(
                max_iter=int(hgb_cfg.get("max_iter", 200)),
                learning_rate=float(hgb_cfg.get("learning_rate", 0.05)),
                max_depth=int(hgb_cfg.get("max_depth", 6)),
                min_samples_leaf=int(hgb_cfg.get("min_samples_leaf", 20)),
                l2_regularization=float(hgb_cfg.get("l2_regularization", 1.0)),
                early_stopping=bool(hgb_cfg.get("early_stopping", True)),
                n_iter_no_change=int(hgb_cfg.get("n_iter_no_change", 15)),
                random_state=random_state,
            ),
            sample_weight_train,
        ),
    }

    selected = models_cfg.get("candidates")
    if selected:
        return {name: all_models[name] for name in selected if name in all_models}
    return all_models


def _make_cache_path(
    cache_dir: Path,
    db_path: Path,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str] | None,
) -> Path:
    db_stat = db_path.stat() if db_path.exists() else None
    signature = json.dumps(
        {
            "db_path": str(db_path.resolve()),
            "db_size": db_stat.st_size if db_stat else 0,
            "db_mtime": int(db_stat.st_mtime) if db_stat else 0,
            "numeric_features": list(numeric_features),
            "categorical_features": list(categorical_features or []),
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:12]
    return cache_dir / f"prepared_{digest}.joblib"


def _load_or_prepare_data(
    db_path: str,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str] | None,
    cache_dir: Path,
    use_cache: bool,
) -> tuple[Any, np.ndarray, Any, np.ndarray, Any, np.ndarray, Any, Any, bool]:
    """Load cached prepared matrices when available to avoid repeating SQLite + preprocessing."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = _make_cache_path(
        cache_dir=cache_dir,
        db_path=Path(db_path),
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )

    if use_cache and cache_path.exists():
        cached = joblib.load(cache_path)
        return (
            cached["X_train"],
            cached["y_train"],
            cached["X_val"],
            cached["y_val"],
            cached["X_test"],
            cached["y_test"],
            cached["preprocessor"],
            cached["test_df"],
            True,
        )

    df = load_transactions_ordered(db_path=db_path)
    split = split_chronologically(df)
    X_train, y_train, X_val, y_val, X_test, y_test, preprocessor = prepare_model_matrices(
        split=split,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )

    # Downcast to float32 to cut memory footprint and speed up fitting/inference
    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)
    test_df = split.test_df

    if use_cache:
        joblib.dump(
            {
                "X_train": X_train,
                "y_train": y_train,
                "X_val": X_val,
                "y_val": y_val,
                "X_test": X_test,
                "y_test": y_test,
                "preprocessor": preprocessor,
                "test_df": test_df,
            },
            cache_path,
            compress=1,
        )

    return X_train, y_train, X_val, y_val, X_test, y_test, preprocessor, test_df, False


def train_and_predict(
    db_path: str | None = None,
    numeric_features: Sequence[str] = ENGINEERED_NUMERIC_FEATURES,
    categorical_features: Sequence[str] | None = ENGINEERED_CATEGORICAL_FEATURES,
    artifacts_dir: str = "artifacts",
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    use_cache: bool = True,
    skip_existing: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    """Train candidate models with caching, timing, and MLflow experiment tracking."""
    pipeline_start = time.perf_counter()
    cfg = load_config(config_path)

    random_state = int(cfg.get("project", {}).get("random_state", RANDOM_STATE))
    resolved_db_path = db_path or cfg.get("data", {}).get(
        "sqlite_db_path", "data/fraud_transactions.db"
    )
    mlflow_cfg = cfg.get("mlflow", {})
    tracking_uri = mlflow_cfg.get("tracking_uri", "sqlite:///mlflow.db")
    experiment_name = mlflow_cfg.get("experiment_name", "paysim-fraud-detection")

    out_dir = Path(artifacts_dir)
    models_dir = out_dir / "models"
    preds_dir = out_dir / "predictions"
    cache_dir = out_dir / "cache"
    models_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    data_start = time.perf_counter()
    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        preprocessor,
        test_df,
        cache_hit,
    ) = _load_or_prepare_data(
        db_path=resolved_db_path,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        cache_dir=cache_dir,
        use_cache=use_cache,
    )
    data_load_sec = round(time.perf_counter() - data_start, 3)

    joblib.dump(preprocessor, models_dir / "preprocessor.joblib")
    np.save(preds_dir / "y_val.npy", y_val)
    np.save(preds_dir / "y_test.npy", y_test)
    test_df.to_pickle(preds_dir / "test_df.pkl")

    models = build_models(y_train=y_train, cfg=cfg, random_state=random_state)
    predictions: dict[str, dict[str, np.ndarray]] = {}
    trained_names: list[str] = []
    timings: dict[str, dict[str, float]] = {}

    with mlflow.start_run(run_name="fraud-training-pipeline"):
        mlflow.log_params(
            {
                "random_state": random_state,
                "numeric_features": ",".join(numeric_features),
                "categorical_features": ",".join(categorical_features or []),
                "train_rows": len(y_train),
                "val_rows": len(y_val),
                "test_rows": len(y_test),
                "use_cache": use_cache,
                "cache_hit": cache_hit,
            }
        )
        mlflow.log_metric("data_load_preprocess_sec", data_load_sec)

        for name, (estimator, fit_sample_weight) in models.items():
            model_path = models_dir / f"{name}.joblib"
            val_probs_path = preds_dir / f"{name}_val_probs.npy"
            test_probs_path = preds_dir / f"{name}_test_probs.npy"

            if (
                skip_existing
                and model_path.exists()
                and val_probs_path.exists()
                and test_probs_path.exists()
            ):
                predictions[name] = {
                    "val_probs": np.load(val_probs_path),
                    "test_probs": np.load(test_probs_path),
                }
                trained_names.append(name)
                timings[name] = {"fit_time_sec": 0.0, "predict_time_sec": 0.0}
                print(f"[train] Skipping existing model: {name}")
                continue

            with mlflow.start_run(run_name=name, nested=True):
                fit_start = time.perf_counter()
                if fit_sample_weight is not None:
                    estimator.fit(X_train, y_train, sample_weight=fit_sample_weight)
                else:
                    estimator.fit(X_train, y_train)
                fit_time_sec = round(time.perf_counter() - fit_start, 3)

                pred_start = time.perf_counter()
                val_probs = estimator.predict_proba(X_val)[:, 1]
                test_probs = estimator.predict_proba(X_test)[:, 1]
                predict_time_sec = round(time.perf_counter() - pred_start, 3)

                val_pr_auc = float(average_precision_score(y_val, val_probs))
                val_roc_auc = float(roc_auc_score(y_val, val_probs))
                test_pr_auc = float(average_precision_score(y_test, test_probs))
                test_roc_auc = float(roc_auc_score(y_test, test_probs))

                joblib.dump(estimator, model_path)
                np.save(val_probs_path, val_probs)
                np.save(test_probs_path, test_probs)

                mlflow.log_params(estimator.get_params())
                mlflow.log_metrics(
                    {
                        "fit_time_sec": fit_time_sec,
                        "predict_time_sec": predict_time_sec,
                        "val_pr_auc": val_pr_auc,
                        "val_roc_auc": val_roc_auc,
                        "test_pr_auc": test_pr_auc,
                        "test_roc_auc": test_roc_auc,
                    }
                )
                mlflow.sklearn.log_model(
                    estimator,
                    name=name,
                    skops_trusted_types=["sklearn.tree._tree.Tree",
                                         "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"],
                )

                predictions[name] = {
                    "val_probs": val_probs,
                    "test_probs": test_probs,
                }
                trained_names.append(name)
                timings[name] = {
                    "fit_time_sec": fit_time_sec,
                    "predict_time_sec": predict_time_sec,
                }
                print(
                    f"[train] {name}: fit={fit_time_sec}s | pred={predict_time_sec}s | "
                    f"val_PR_AUC={val_pr_auc:.4f} | test_PR_AUC={test_pr_auc:.4f}"
                )

        total_time_sec = round(time.perf_counter() - pipeline_start, 3)
        mlflow.log_metric("total_pipeline_sec", total_time_sec)

        metadata = {
            "random_state": random_state,
            "numeric_features": list(numeric_features),
            "categorical_features": list(categorical_features or []),
            "models": trained_names,
            "train_rows": len(y_train),
            "val_rows": len(y_val),
            "test_rows": len(y_test),
            "train_fraud_rate": float(np.mean(y_train)) if len(y_train) else 0.0,
            "cache_hit": cache_hit,
            "data_load_preprocess_sec": data_load_sec,
            "total_pipeline_sec": total_time_sec,
            "model_timings": timings,
        }
        metadata_path = out_dir / "run_metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        mlflow.log_artifact(str(metadata_path))

    return predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train fraud detection models with MLOps.")
    parser.add_argument("--no-cache", action="store_true", help="Disable prepared data cache.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip models whose joblib and probability files already exist.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_predict(use_cache=not args.no_cache, skip_existing=args.skip_existing)
