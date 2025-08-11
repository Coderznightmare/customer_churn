from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse, Response
from pydantic import BaseModel

try:  # allow running from within package dir or repo root
    from ml.predict import LoadedModel, load_latest_model, predict_payload
except ImportError:  # running as package: customer_churn.api.app
    from customer_churn.ml.predict import LoadedModel, load_latest_model, predict_payload


app = FastAPI(title="Churn Prediction API", version="1.0.0")

MODEL: Optional[LoadedModel] = None
# Resolve project root as the package directory (customer_churn)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = PROJECT_ROOT / "reports/predictions_log.csv"


class Payload(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: float
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float
    tenure_bucket: Optional[str] = None
    charges_per_tenure: Optional[float] = None


def _bootstrap_model_if_missing() -> LoadedModel:
    global MODEL
    model = load_latest_model(models_dir=str(PROJECT_ROOT / "models"))
    if model is not None:
        return model

    # Fallback: train a tiny baseline on processed data if available
    processed_path = PROJECT_ROOT / "data/processed/churn_processed.parquet"
    if processed_path.exists():
        from sklearn.linear_model import LogisticRegression
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        from sklearn.pipeline import Pipeline

        df = pd.read_parquet(processed_path)
        target = "Churn"
        y = (df[target] == "Yes").astype(int)
        X = df.drop(columns=[target])
        numerical = ["tenure", "MonthlyCharges", "TotalCharges"]
        categorical = [
            c for c in X.columns if c not in numerical
        ]
        pre = ColumnTransformer([
            ("num", StandardScaler(with_mean=False), numerical),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), categorical),
        ])
        pipe = Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=200))])
        pipe.fit(X, y)
        # Save to models directory
        (PROJECT_ROOT / "models").mkdir(exist_ok=True)
        import joblib

        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        out = PROJECT_ROOT / "models" / f"model_v1.0_{ts}.joblib"
        joblib.dump(pipe, out)
        MODEL = load_latest_model(models_dir=str(PROJECT_ROOT / "models"))
        return MODEL  # type: ignore[return-value]

    # Attempt to run ETL to produce processed parquet from config and retry training
    try:
        try:
            from etl.extract_load import main as etl_main
        except ImportError:
            from customer_churn.etl.extract_load import main as etl_main

        etl_main(str(PROJECT_ROOT / "config/config.yml"), to_parquet=True, to_postgres=False)
        return _bootstrap_model_if_missing()
    except Exception as e:  # pragma: no cover - best effort fallback
        raise RuntimeError("No model available and ETL bootstrap failed.") from e

    raise RuntimeError("No model available and no processed data to bootstrap.")


@app.on_event("startup")
def startup_event() -> None:
    global MODEL
    try:
        MODEL = load_latest_model()
        if MODEL is None:
            # Best-effort bootstrap; stay up even if it fails
            MODEL = _bootstrap_model_if_missing()
    except Exception:
        MODEL = None
    LOG_PATH.parent.mkdir(exist_ok=True)
    if not LOG_PATH.exists():
        with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "prediction", "probability", "model_version"])  # minimal header


@app.get("/health")
def health() -> Dict[str, Any]:
    ok = MODEL is not None
    return {
        "status": "ok" if ok else "loading",
        "model_version": MODEL.version if ok else None,
        "model_path": MODEL.path if ok else None,
    }


@app.get("/")
def root() -> RedirectResponse:
    # Redirect root to interactive docs to avoid 404s when opening base URL
    return RedirectResponse(url="/docs", status_code=302)


@app.get("/favicon.ico")
def favicon() -> Response:
    # Avoid noisy 404s from browser requesting favicon
    return Response(status_code=204)


@app.post("/predict")
def predict(payload: Payload) -> Dict[str, Any]:
    if MODEL is None:
        # Lazy bootstrap attempt for first call in test env
        try:
            model = _bootstrap_model_if_missing()
            globals()["MODEL"] = model
        except Exception:
            raise HTTPException(status_code=503, detail="Model not loaded")
    label, proba = predict_payload(MODEL.model, payload.model_dump())
    result = {
        "prediction": "Yes" if label == 1 else "No",
        "probability": proba,
        "model_version": MODEL.version,
    }
    # Log
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([datetime.utcnow().isoformat(), result["prediction"], result["probability"], result["model_version"]])
    return result

