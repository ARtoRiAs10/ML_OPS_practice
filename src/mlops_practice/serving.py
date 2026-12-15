"""Serving app (SKILL Module C): model loaded ONCE at startup from the registry
(checksum-verified), bounded validated inputs, /health + /ready endpoints.
The template this replaces loaded a GPT-2 pipeline at import time and ran on
EOL Python 3.8 with tensorflow/transformers — see AUDIT.md."""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import TrainConfig
from .registry import Registry

_state: dict = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    cfg = TrainConfig()
    model, metrics, _ = Registry(cfg.artifact_dir).load_latest(cfg.model_name)
    _state["model"], _state["metrics"], _state["n_features"] = model, metrics, cfg.n_features
    yield
    _state.clear()


app = FastAPI(title="ML_OPS_practice serving", version="1.0.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    features: list[float] = Field(min_length=1, max_length=1000)


@app.get("/health")
def health():
    return {"status": "healthy" if _state else "loading"}


@app.get("/ready")
def ready():
    if not _state:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ready", "metrics": _state["metrics"]}


@app.post("/predict")
def predict(req: PredictRequest):
    if not _state:
        raise HTTPException(status_code=503, detail="model not loaded")
    if len(req.features) != _state["n_features"]:
        raise HTTPException(status_code=422,
                            detail=f"expected {_state['n_features']} features, got {len(req.features)}")
    return {"prediction": int(_state["model"].predict([req.features])[0])}
