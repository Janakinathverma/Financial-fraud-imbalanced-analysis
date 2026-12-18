import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


CONFIG_PATH = Path("configs/config.yaml")


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def calculate_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    breakpoints = np.quantile(expected, np.linspace(0, 1, bins + 1))
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 2:
        return 0.0

    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)

    eps = 1e-6
    expected_pct = np.clip(expected_counts / max(len(expected), 1), eps, None)
    actual_pct = np.clip(actual_counts / max(len(actual), 1), eps, None)

    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


def evaluate_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_cols: list[str],
    warning_threshold: float = 0.10,
    alert_threshold: float = 0.25,
) -> pd.DataFrame:
    rows = []
    for col in numeric_cols:
        if col not in reference_df.columns or col not in current_df.columns:
            continue

        psi = calculate_psi(
            reference_df[col].dropna().to_numpy(),
            current_df[col].dropna().to_numpy(),
        )
        if psi >= alert_threshold:
            status = "ALERT"
        elif psi >= warning_threshold:
            status = "WARNING"
        else:
            status = "STABLE"

        rows.append({"feature": col, "psi": round(psi, 4), "status": status})

    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    mon_cfg = cfg.get("monitoring", {})
    warning_th = float(mon_cfg.get("psi_warning_threshold", 0.10))
    alert_th = float(mon_cfg.get("psi_alert_threshold", 0.25))

    raw_csv = Path(cfg["data"]["raw_csv_path"])
    if not raw_csv.exists():
        print(f"[monitor] Dataset not found at {raw_csv}. Exiting.")
        sys.exit(1)

    df = pd.read_csv(raw_csv, usecols=["step", "amount"]).sort_values("step")
    split_idx = int(len(df) * cfg["split"]["train_ratio"])
    ref_df = df.iloc[:split_idx]
    cur_df = df.iloc[split_idx:]

    report_df = evaluate_drift(
        ref_df,
        cur_df,
        numeric_cols=["amount", "step"],
        warning_threshold=warning_th,
        alert_threshold=alert_th,
    )

    reports_dir = Path(cfg["artifacts"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / "drift_psi_report.csv"
    report_df.to_csv(out_path, index=False)

    print(report_df.to_string(index=False))
    if (report_df["status"] == "ALERT").any():
        print("[monitor] Drift ALERT detected — consider retraining the model.")
        sys.exit(2)


if __name__ == "__main__":
    main()
