from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from data.load_ledger import load_ledger_to_sqlite
from src.evalute import run_evaluation
from src.train import train_and_predict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the end-to-end Financial Fraud Detection & Imbalanced Anomaly pipeline."
    )
    parser.add_argument("--csv-path", default="data/ledger.csv", help="Path to source CSV file.")
    parser.add_argument("--db-path", default="data/fraud_transactions.db", help="Path to SQLite database.")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Directory for saved models and reports.")
    parser.add_argument("--chunksize", type=int, default=100_000, help="Chunk size for CSV ingestion.")
    parser.add_argument("--cost-fn", type=float, default=10.0, help="Cost of a false negative.")
    parser.add_argument("--cost-fp", type=float, default=1.0, help="Cost of a false positive.")
    parser.add_argument("--skip-load", action="store_true", help="Skip CSV -> SQLite loading if DB already exists.")
    parser.add_argument("--skip-train", action="store_true", help="Skip model training step.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip evaluation and report generation step.")
    parser.add_argument("--launch-app", action="store_true", help="Launch Streamlit dashboard after pipeline finishes.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    db_file = Path(args.db_path)

    if not args.skip_load:
        if db_file.exists():
            print(f"[Load] '{db_file}' already exists; loading/refreshing from '{args.csv_path}'...")
        else:
            print(f"[Load] Ingesting '{args.csv_path}' into '{db_file}'...")
        total_rows = load_ledger_to_sqlite(
            csv_path=args.csv_path,
            db_path=args.db_path,
            chunksize=args.chunksize,
        )
        print(f"[Load] Completed: {total_rows} rows in SQLite.")
    else:
        print("[Load] Skipped (--skip-load).")

    if not args.skip_train:
        print("[Train] Training baseline and ensemble models...")
        train_and_predict(
            db_path=args.db_path,
            numeric_features=("amount", "log_amount", "hour_of_day", "is_high_risk_type"),
            categorical_features=("tx_type",),
            artifacts_dir=args.artifacts_dir,
        )
        print(f"[Train] Completed. Models & predictions saved in '{args.artifacts_dir}/'.")
    else:
        print("[Train] Skipped (--skip-train).")

    if not args.skip_eval:
        print("[Evaluate] Tuning decision threshold and computing drift/error reports...")
        results = run_evaluation(
            artifacts_dir=args.artifacts_dir,
            cost_fn=args.cost_fn,
            cost_fp=args.cost_fp,
        )
        print("\n--- Model Comparison (Test Split) ---")
        print(results["summary_df"].to_string(index=False))
    else:
        print("[Evaluate] Skipped (--skip-eval).")

    if args.launch_app:
        print("\n[App] Launching Streamlit dashboard...")
        subprocess.run([sys.executable, "-m", "streamlit", "run", "src/app.py"], check=True)


if __name__ == "__main__":
    main()