from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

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


def add_domain_features(df: pd.DataFrame, inplace: bool = False) -> pd.DataFrame:
    """Create row-level, leakage-free domain features from step, amount, and tx_type."""
    out = df if inplace else df.copy()

    # Accept API payload column name ("type") seamlessly if "tx_type" isn't present
    if "tx_type" not in out.columns and "type" in out.columns:
        out["tx_type"] = out["type"]

    amount = out["amount"].to_numpy(dtype=np.float32, copy=False)
    step = out["step"].to_numpy(dtype=np.int32, copy=False)

    out["amount"] = amount
    out["log_amount"] = np.log1p(np.clip(amount, a_min=0.0, a_max=None)).astype(np.float32)
    out["hour_of_day"] = (step % 24).astype(np.float32)
    out["is_high_risk_type"] = out["tx_type"].isin(["TRANSFER", "CASH_OUT"]).astype(np.float32)
    return out


def load_transactions_ordered(
    db_path: str = "data/fraud_transactions.db",
    include_ids: bool = True,
) -> pd.DataFrame:
    """Load transactions from SQLite ordered strictly by step."""
    engine = get_engine(db_path)

    columns = [
        Transaction.step,
        Transaction.tx_type,
        Transaction.amount,
        Transaction.is_fraud,
    ]
    if include_ids:
        columns.extend([Transaction.name_orig, Transaction.name_dest])

    stmt = select(*columns).order_by(Transaction.step.asc())
    with engine.connect() as conn:
        df = pd.read_sql(stmt, conn)

    df["step"] = pd.to_numeric(df["step"], errors="raise").astype(np.int32)
    df["is_fraud"] = df["is_fraud"].astype(np.int8)
    df = add_domain_features(df, inplace=True)
    return df.reset_index(drop=True)


def split_chronologically(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> TimeSplitData:
    """Split time-ordered transactions into train, validation, and test without shuffling."""
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to less than 1.0.")

    # Skip expensive mergesort when SQLite already returned rows sorted by step
    if not df["step"].is_monotonic_increasing:
        df_sorted = df.sort_values(["step"], kind="mergesort").reset_index(drop=True)
    else:
        df_sorted = df

    n = len(df_sorted)
    train_end = int(n * train_frac)
    val_end = train_end + int(n * val_frac)

    train_df = df_sorted.iloc[:train_end]
    val_df = df_sorted.iloc[train_end:val_end]
    test_df = df_sorted.iloc[val_end:].copy()  # only copy test_df if saved separately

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
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                        dtype=np.float32,
                    ),
                ),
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

    X_train = np.asarray(preprocessor.fit_transform(split.train_df), dtype=np.float32)
    X_val = np.asarray(preprocessor.transform(split.val_df), dtype=np.float32)
    X_test = np.asarray(preprocessor.transform(split.test_df), dtype=np.float32)

    y_train = split.train_df[target_col].to_numpy(dtype=np.int8)
    y_val = split.val_df[target_col].to_numpy(dtype=np.int8)
    y_test = split.test_df[target_col].to_numpy(dtype=np.int8)

    return X_train, y_train, X_val, y_val, X_test, y_test, preprocessor
