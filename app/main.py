from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import HeartInput, PredictionOut

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "heart_model.joblib"

app = FastAPI(title="Heart Disease Prediction API", version="1.0.0")

bundle = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


@app.get("/")
def root():
    return {"message": "Heart Disease Prediction API. See /docs"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": bundle is not None}


@app.get("/info")
def info():
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "model_type": type(bundle["model"].named_steps["clf"]).__name__,
        "features": bundle["features"],
        "n_features": len(bundle["features"]),
    }


@app.post("/predict", response_model=PredictionOut)
def predict(payload: HeartInput):
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    row = pd.DataFrame([payload.model_dump()])[bundle["features"]]
    model = bundle["model"]
    prob = float(model.predict_proba(row)[0][1])
    return PredictionOut(heart_disease=bool(model.predict(row)[0]), probability=round(prob, 4))
