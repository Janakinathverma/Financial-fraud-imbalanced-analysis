from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight

from src.preprocess import (
    load_transactions_ordered,
    prepare_model_matrices,
    split_chronologically,
)

RANDOM_STATE = 42


def build_models(y_train: np.ndarray, random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Create baseline and ensemble models for imbalanced fraud detection."""
    sample_weight_train = compute_sample_weight(class_weight="balanced", y=y_train)

    return {
        "logreg_unweighted": (
            LogisticRegression(max_iter=1000, random_state=random_state),
            None,
        ),
        "logreg_balanced": (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
            None,
        ),
        "random_forest_balanced": (
            RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=random_state,
            ),
            None,
        ),
        "hist_gb_weighted": (
            HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                max_depth=6,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=random_state,
            ),
            sample_weight_train,
        ),
    }


def train_and_predict(
    db_path: str = "data/fraud_transactions.db",
    numeric_features: Sequence[str] = ("amount",),
    categorical_features: Sequence[str] | None = None,
    artifacts_dir: str = "artifacts",
) -> dict[str, dict[str, np.ndarray]]:
    """Train all candidate models on the train split and save val/test probabilities."""
    out_dir = Path(artifacts_dir)
    models_dir = out_dir / "models"
    preds_dir = out_dir / "predictions"
    models_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    df = load_transactions_ordered(db_path=db_path)
    split = split_chronologically(df)

    X_train, y_train, X_val, y_val, X_test, y_test, preprocessor = prepare_model_matrices(
        split=split,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )

    joblib.dump(preprocessor, models_dir / "preprocessor.joblib")
    np.save(preds_dir / "y_val.npy", y_val)
    np.save(preds_dir / "y_test.npy", y_test)
    split.test_df.to_pickle(preds_dir / "test_df.pkl")

    models = build_models(y_train=y_train, random_state=RANDOM_STATE)
    predictions: dict[str, dict[str, np.ndarray]] = {}
    trained_names: list[str] = []

    for name, (estimator, fit_sample_weight) in models.items():
        if fit_sample_weight is not None:
            estimator.fit(X_train, y_train, sample_weight=fit_sample_weight)
        else:
            estimator.fit(X_train, y_train)

        val_probs = estimator.predict_proba(X_val)[:, 1]
        test_probs = estimator.predict_proba(X_test)[:, 1]

        joblib.dump(estimator, models_dir / f"{name}.joblib")
        np.save(preds_dir / f"{name}_val_probs.npy", val_probs)
        np.save(preds_dir / f"{name}_test_probs.npy", test_probs)

        predictions[name] = {
            "val_probs": val_probs,
            "test_probs": test_probs,
        }
        trained_names.append(name)

    with open(out_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "random_state": RANDOM_STATE,
                "numeric_features": list(numeric_features),
                "categorical_features": list(categorical_features or []),
                "models": trained_names,
                "train_rows": int(len(y_train)),
                "val_rows": int(len(y_val)),
                "test_rows": int(len(y_test)),
                "train_fraud_rate": float(np.mean(y_train)) if len(y_train) else 0.0,
            },
            f,
            indent=2,
        )

    return predictions


if __name__ == "__main__":
    train_and_predict()