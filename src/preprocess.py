from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import inspect, select, text

from sql.schema import Transaction, get_engine

ENGINEERED_NUMERIC_FEATURES = ("amount", "log_amount", "hour_of_day", "is_high_risk_type")
ENGINEERED_CATEGORICAL_FEATURES = ("tx_type",)
KAGGLE_DATASET_SLUG = "ealaxi/paysim1"
PAYSIM_CSV_NAME = "PS_20174392719_1491204439457_log.csv"

PAYSIM_RENAME_MAP = {
    "type": "tx_type",
    "isFraud": "is_fraud",
    "isFlaggedFraud": "is_flagged_fraud",
    "nameOrig": "name_orig",
    "oldbalanceOrg": "oldbalance_org",
    "newbalanceOrig": "newbalance_orig",
    "nameDest": "name_dest",
    "oldbalanceDest": "oldbalance_dest",
    "newbalanceDest": "newbalance_dest",
}


@dataclass
class TimeSplitData:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame


def _download_paysim_csv(local_csv_path: str | Path = "data/ledger.csv") -> Path:
    """Return local CSV if present; otherwise download PaySim dataset via kagglehub."""
    local_path = Path(local_csv_path)
    if local_path.exists():
        return local_path

    import kagglehub

    dataset_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET_SLUG))
    expected_csv = dataset_dir / PAYSIM_CSV_NAME
    if expected_csv.exists():
        return expected_csv

    csv_files = list(dataset_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV file found in downloaded dataset dir: {dataset_dir}")
    return csv_files[0]


def ensure_transactions_table_populated(
    db_path: str = "data/fraud_transactions.db",
    csv_path: str | Path = "data/ledger.csv",
    chunksize: int = 100_000,
) -> None:
    """Ensure SQLite transactions table exists and has rows, downloading via kagglehub if needed."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    engine = get_engine(db_path)
    table_name = Transaction.__tablename__

    inspector = inspect(engine)
    if inspector.has_table(table_name):
        with engine.connect() as conn:
            row_count = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}")).scalar() or 0
        if row_count > 0:
            return

    print(f"[preprocess] '{table_name}' missing/empty in {db_path}. Fetching PaySim dataset...")
    source_csv = _download_paysim_csv(local_csv_path=csv_path)
    print(f"[preprocess] Loading CSV into SQLite from: {source_csv}")

    Transaction.metadata.create_all(engine)
    schema_cols = [col.name for col in Transaction.__table__.columns if col.name != "id"]

    total_rows = 0
    for chunk in pd.read_csv(source_csv, chunksize=chunksize):
        chunk = chunk.rename(columns=PAYSIM_RENAME_MAP)
        keep_cols = [col for col in schema_cols if col in chunk.columns]
        chunk[keep_cols].to_sql(table_name, engine, if_exists="append", index=False)
        total_rows += len(chunk)
        print(f"[preprocess] Inserted {total_rows:,} rows...")

    print(f"[preprocess] Done! SQLite table '{table_name}' ready with {total_rows:,} rows.")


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
    auto_download: bool = True,
) -> pd.DataFrame:
    """Load transactions from SQLite ordered strictly by step."""
    if auto_download:
        ensure_transactions_table_populated(db_path=db_path)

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
