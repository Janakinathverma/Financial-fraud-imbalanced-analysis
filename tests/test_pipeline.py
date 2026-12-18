from pathlib import Path

import numpy as np
import pandas as pd
import yaml


CONFIG_PATH = Path("configs/config.yaml")
LEAKAGE_COLS = [
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_synthetic_paysim(n_rows: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    steps = np.sort(rng.integers(1, 100, size=n_rows))
    return pd.DataFrame(
        {
            "step": steps,
            "type": rng.choice(["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN"], size=n_rows),
            "amount": rng.uniform(10.0, 50000.0, size=n_rows),
            "oldbalanceOrg": rng.uniform(0.0, 100000.0, size=n_rows),
            "newbalanceOrig": rng.uniform(0.0, 100000.0, size=n_rows),
            "oldbalanceDest": rng.uniform(0.0, 100000.0, size=n_rows),
            "newbalanceDest": rng.uniform(0.0, 100000.0, size=n_rows),
            "isFraud": rng.choice([0, 1], size=n_rows, p=[0.95, 0.05]),
        }
    )


def test_config_loads_and_has_required_keys():
    cfg = load_config()
    assert "data" in cfg
    assert "split" in cfg
    assert "cost_matrix" in cfg
    assert abs(
        cfg["split"]["train_ratio"]
        + cfg["split"]["val_ratio"]
        + cfg["split"]["test_ratio"]
        - 1.0
    ) < 1e-9
    for col in LEAKAGE_COLS:
        assert col in cfg["data"]["excluded_leakage_cols"]


def test_leakage_columns_excluded():
    cfg = load_config()
    df = make_synthetic_paysim()
    drop_cols = cfg["data"]["excluded_leakage_cols"]
    cleaned = df.drop(columns=drop_cols, errors="ignore")

    for col in LEAKAGE_COLS:
        assert col not in cleaned.columns
    assert "step" in cleaned.columns
    assert "amount" in cleaned.columns
    assert "isFraud" in cleaned.columns


def test_chronological_split_has_no_temporal_leakage():
    cfg = load_config()
    df = make_synthetic_paysim(n_rows=300).sort_values("step").reset_index(drop=True)

    n = len(df)
    train_end = int(n * cfg["split"]["train_ratio"])
    val_end = train_end + int(n * cfg["split"]["val_ratio"])

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    assert train_df["step"].max() <= val_df["step"].min()
    assert val_df["step"].max() <= test_df["step"].min()
    assert len(train_df) + len(val_df) + len(test_df) == n


def test_cost_based_threshold_calculation():
    cfg = load_config()
    c_fn = cfg["cost_matrix"]["c_fn"]
    c_fp = cfg["cost_matrix"]["c_fp"]

    y_true = np.array([0, 0, 0, 1, 1])
    y_probs = np.array([0.05, 0.20, 0.60, 0.30, 0.85])

    best_tau = None
    best_cost = float("inf")
    for tau in np.linspace(0.05, 0.95, 19):
        y_pred = (y_probs >= tau).astype(int)
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        cost = c_fn * fn + c_fp * fp
        if cost < best_cost:
            best_cost = cost
            best_tau = tau

    assert best_tau is not None
    assert 0.0 < best_tau < 1.0
    assert best_cost == 10.0  # At tau ~0.25–0.30: 0 FN, 1 FP -> cost = 10.0
