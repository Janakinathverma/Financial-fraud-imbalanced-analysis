from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
import time
from pathlib import Path

from src.evalute import run_evaluation
from src.preprocess import ENGINEERED_CATEGORICAL_FEATURES, ENGINEERED_NUMERIC_FEATURES
from src.train import train_and_predict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the end-to-end Financial Fraud Detection MLOps pipeline."
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument("--csv-path", default="data/ledger.csv", help="Path to source CSV file.")
    parser.add_argument(
        "--db-path", default="data/fraud_transactions.db", help="Path to SQLite database."
    )
    parser.add_argument(
        "--artifacts-dir", default="artifacts", help="Directory for saved models and reports."
    )
    parser.add_argument("--chunksize", type=int, default=100_000, help="Chunk size for CSV ingestion.")
    parser.add_argument(
        "--cost-fn",
        type=float,
        default=None,
        help="Override false negative cost (defaults to configs/config.yaml).",
    )
    parser.add_argument(
        "--cost-fp",
        type=float,
        default=None,
        help="Override false positive cost (defaults to configs/config.yaml).",
    )

    # Pipeline control & speedup flags
    parser.add_argument(
        "--skip-load",
        action="store_true",
        help="Skip CSV -> SQLite loading if DB already exists.",
    )
    parser.add_argument("--skip-train", action="store_true", help="Skip model training step.")
    parser.add_argument(
        "--skip-eval", action="store_true", help="Skip evaluation and report generation step."
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable prepared float32 matrix caching during training.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip training models whose joblib and probability artifacts already exist.",
    )
    parser.add_argument(
        "--skip-shift",
        action="store_true",
        help="Skip synthetic covariate shift stress-testing for faster evaluation.",
    )

    # MLOps extras
    parser.add_argument(
        "--run-monitor",
        action="store_true",
        help="Run PSI drift monitoring (src.monitor) after evaluation.",
    )
    parser.add_argument(
        "--launch-api",
        action="store_true",
        help="Launch FastAPI serving endpoint (port 8000) after pipeline finishes.",
    )
    parser.add_argument(
        "--launch-app",
        action="store_true",
        help="Launch Streamlit dashboard (port 8501) after pipeline finishes.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline_start = time.perf_counter()
    db_file = Path(args.db_path)

    if not args.skip_load:
        step_start = time.perf_counter()
        if db_file.exists():
            print(f"[Load] '{db_file}' already exists; loading/refreshing from '{args.csv_path}'...")
        else:
            print(f"[Load] Ingesting '{args.csv_path}' into '{db_file}'...")
        try:
            load_module = importlib.import_module("data.load_ledger")
            load_ledger_to_sqlite = load_module.load_ledger_to_sqlite
        except ModuleNotFoundError as exc:
            raise FileNotFoundError(
                "data/load_ledger.py not found. Restore it to run CSV -> SQLite loading, "
                "or re-run with --skip-load."
            ) from exc
        total_rows = load_ledger_to_sqlite(
            csv_path=args.csv_path,
            db_path=args.db_path,
            chunksize=args.chunksize,
        )
        print(f"[Load] Completed: {total_rows} rows in {time.perf_counter() - step_start:.2f}s.")
    else:
        print("[Load] Skipped (--skip-load).")

    if not args.skip_train:
        step_start = time.perf_counter()
        print("[Train] Training baseline and ensemble models (MLflow tracked)...")
        train_and_predict(
            db_path=args.db_path,
            numeric_features=ENGINEERED_NUMERIC_FEATURES,
            categorical_features=ENGINEERED_CATEGORICAL_FEATURES,
            artifacts_dir=args.artifacts_dir,
            config_path=args.config,
            use_cache=not args.no_cache,
            skip_existing=args.skip_existing,
        )
        print(
            f"[Train] Completed in {time.perf_counter() - step_start:.2f}s. "
            f"Artifacts saved in '{args.artifacts_dir}/'."
        )
    else:
        print("[Train] Skipped (--skip-train).")

    if not args.skip_eval:
        step_start = time.perf_counter()
        print("[Evaluate] Tuning decision threshold and computing drift/error reports...")
        results = run_evaluation(
            artifacts_dir=args.artifacts_dir,
            cost_fn=args.cost_fn,
            cost_fp=args.cost_fp,
            config_path=args.config,
            skip_shift=args.skip_shift,
        )
        print(f"[Evaluate] Completed in {time.perf_counter() - step_start:.2f}s.")
        print("\n--- Model Comparison (Test Split) ---")
        print(results["summary_df"].to_string(index=False))
    else:
        print("[Evaluate] Skipped (--skip-eval).")

    if args.run_monitor:
        step_start = time.perf_counter()
        print("\n[Monitor] Running PSI drift monitoring...")
        proc = subprocess.run([sys.executable, "-m", "src.monitor"], check=False)
        if proc.returncode == 2:
            print("[Monitor] Drift ALERT detected (exit code 2). Consider retraining.")
        elif proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, proc.args)
        print(f"[Monitor] Completed in {time.perf_counter() - step_start:.2f}s.")

    print(f"\n[Pipeline] Total elapsed time: {time.perf_counter() - pipeline_start:.2f}s.")

    if args.launch_api:
        print("\n[API] Launching FastAPI server on http://0.0.0.0:8000 ...")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "src.api:app",
                "--host",
                "0.0.0.0",
                "--port",
                "8000",
            ],
            check=True,
        )
    elif args.launch_app:
        print("\n[App] Launching Streamlit dashboard on http://localhost:8501 ...")
        subprocess.run([sys.executable, "-m", "streamlit", "run", "src/app.py"], check=True)


if __name__ == "__main__":
    main()
