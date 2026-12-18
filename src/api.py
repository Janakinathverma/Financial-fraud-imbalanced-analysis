from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field


CONFIG_PATH = Path("configs/config.yaml")
DEFAULT_THRESHOLD = 0.50


def load_config() -> dict:
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


CONFIG = load_config()
MODELS_DIR = Path(CONFIG.get("artifacts", {}).get("models_dir", "artifacts/models"))

app = FastAPI(
    title="Financial Fraud Detection API",
    version="1.0.0",
    description="Leakage-free PaySim fraud inference API with cost-tuned threshold.",
)

model = None
model_version = "unloaded"
threshold = DEFAULT_THRESHOLD


def load_latest_model() -> None:
    global model, model_version, threshold
    if not MODELS_DIR.exists():
        return

    candidates = sorted(MODELS_DIR.glob("*.joblib")) + sorted(MODELS_DIR.glob("*.pkl"))
    if not candidates:
        return

    latest_path = candidates[-1]
    bundle = joblib.load(latest_path)

    # Supports either a raw sklearn pipeline or a dict {"model": ..., "threshold": ...}
    if isinstance(bundle, dict) and "model" in bundle:
        model = bundle["model"]
        threshold = float(bundle.get("threshold", DEFAULT_THRESHOLD))
    else:
        model = bundle
        threshold = DEFAULT_THRESHOLD

    model_version = latest_path.stem


load_latest_model()


class TransactionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int = Field(..., ge=0, description="Hour step from the start of simulation")
    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    amount: float = Field(..., ge=0.0, description="Transaction amount")


class PredictionOutput(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold_used: float
    model_version: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_version": model_version,
        "threshold": threshold,
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(tx: TransactionInput):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="No trained model artifact found in artifacts/models/. Run training first.",
        )

    df = pd.DataFrame([tx.model_dump()])
    prob = float(model.predict_proba(df)[0][1])
    is_fraud = bool(prob >= threshold)

    return PredictionOutput(
        fraud_probability=round(prob, 6),
        is_fraud=is_fraud,
        threshold_used=threshold,
        model_version=model_version,
    )
