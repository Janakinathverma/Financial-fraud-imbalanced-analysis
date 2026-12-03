from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import select

from sql.schema import Transaction, get_engine

ENGINEERED_NUMERIC_FEATURES = ("amount", "log_amount", "hour_of_day", "is_high_risk_type")
ENGINEERED_CATEGORICAL_FEATURES = ("tx_type",)


@dataclass
class TimeSplitData:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create row-level, leakage-free domain features from step, amount, and tx_type."""
    out = df.copy()
    out["log_amount"] = np.log1p(np.clip(out["amount"].astype(float), a_min=0.0, a_max=None))
    out["hour_of_day"] = (out["step"].astype(int) % 24).astype(float)
    out["is_high_risk_type"] = out["tx_type"].isin(["TRANSFER", "CASH_OUT"]).astype(float)
    return out


def load_transactions_ordered(db_path: str = "data/fraud_transactions.db") -> pd.DataFrame:
    """Load transactions from SQLite ordered strictly by step."""
    engine = get_engine(db_path)
    stmt = (
        select(
            Transaction.step,
            Transaction.tx_type,
            Transaction.amount,
            Transaction.name_orig,
            Transaction.name_dest,
            Transaction.is_fraud,
        )
        .order_by(Transaction.step.asc())
    )
    with engine.connect() as conn:
        df = pd.read_sql(stmt, conn)

    df["step"] = pd.to_numeric(df["step"], errors="raise").astype(int)
    df = add_domain_features(df)
    return df.reset_index(drop=True)


def split_chronologically(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> TimeSplitData:
    """Split time-ordered transactions into train, validation, and test without shuffling."""
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to less than 1.0.")

    df_sorted = df.sort_values(["step"], kind="mergesort").reset_index(drop=True)
    n = len(df_sorted)
    train_end = int(n * train_frac)
    val_end = train_end + int(n * val_frac)

    train_df = df_sorted.iloc[:train_end].copy()
    val_df = df_sorted.iloc[train_end:val_end].copy()
    test_df = df_sorted.iloc[val_end:].copy()

    if not train_df.empty and not val_df.empty:
        assert train_df["step"].max() <= val_df["step"].min(), (
            "Chronological leak detected between train and validation splits."
        )
    if not val_df.empty and not test_df.empty:
        assert val_df["step"].max() <= test_df["step"].min(), (
            "Chronological leak detected between validation and test splits."
        )

    return TimeSplitData(train_df=train_df, val_df=val_df, test_df=test_df)


def build_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str] | None = None,
) -> ColumnTransformer:
    """Build a leakage-free preprocessor to be fit ONLY on training data."""
    categorical_features = list(categorical_features or [])
    numeric_features = list(numeric_features)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    transformers = [("num", numeric_pipeline, numeric_features)]

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def prepare_model_matrices(
    split: TimeSplitData,
    numeric_features: Sequence[str] = ENGINEERED_NUMERIC_FEATURES,
    categorical_features: Sequence[str] | None = ENGINEERED_CATEGORICAL_FEATURES,
    target_col: str = "is_fraud",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, ColumnTransformer]:
    """Fit preprocessor strictly on train_df, then transform train, val, and test."""
    preprocessor = build_preprocessor(numeric_features, categorical_features)

    X_train = preprocessor.fit_transform(split.train_df)
    X_val = preprocessor.transform(split.val_df)
    X_test = preprocessor.transform(split.test_df)

    y_train = split.train_df[target_col].to_numpy(dtype=int)
    y_val = split.val_df[target_col].to_numpy(dtype=int)
    y_test = split.test_df[target_col].to_numpy(dtype=int)

    return X_train, y_train, X_val, y_val, X_test, y_test, preprocessor