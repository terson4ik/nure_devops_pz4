"""HTTP API для prediction'у: класифікація сорту вина за хімічним складом."""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

DEFAULT_MODEL_PATH = "/model/model.joblib"


class PredictRequest(BaseModel):
    features: list[float]


def _load_artifacts(model_path: Path):
    bundle = joblib.load(model_path) if model_path.is_file() else None
    metrics_path = model_path.with_name("metrics.json")
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        metrics = {}
    return bundle, metrics


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Шлях читаємо під час старту (а не при імпорті), щоб тести могли його підміняти.
    model_path = Path(os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))
    app.state.bundle, app.state.metrics = _load_artifacts(model_path)
    yield


app = FastAPI(title="Wine cultivar classifier", version="1.0.0", lifespan=lifespan)


def _require_bundle():
    bundle = app.state.bundle
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return bundle


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": app.state.bundle is not None}


@app.get("/info")
def info():
    bundle = _require_bundle()
    model = bundle["model"]
    return {
        "features": bundle["features"],
        "classes": [f"cultivar_{int(c)}" for c in model.classes_],
        "metrics": app.state.metrics,
    }


@app.post("/predict")
def predict(req: PredictRequest):
    bundle = _require_bundle()
    expected = len(bundle["features"])
    if len(req.features) != expected:
        raise HTTPException(
            status_code=422,
            detail=f"Expected {expected} features, got {len(req.features)}",
        )
    model = bundle["model"]
    proba = model.predict_proba(np.array([req.features]))[0]
    best = int(proba.argmax())
    class_id = int(model.classes_[best])
    return {
        "class_id": class_id,
        "class_name": f"cultivar_{class_id}",
        "probability": round(float(proba[best]), 4),
        "model_build": app.state.metrics.get("build"),
    }
