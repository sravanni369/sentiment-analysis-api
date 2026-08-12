"""FastAPI service wrapping the sentiment pipeline.

Design notes worth stating, because they are the parts that bite in production:

- The model is loaded once at startup, not per request. Loading a joblib
  pipeline takes ~200 ms; doing that per request would dominate latency.
- A missing model file does not crash the process. The service starts, /health
  reports degraded, and prediction endpoints return 503. A container that
  crash-loops on a missing artifact tells your orchestrator nothing useful.
- Batch size is capped. Without a cap, one caller posting 100k strings blocks
  the event loop and takes the service down for everyone.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import model as model_module

MAX_BATCH = 256
state: dict = {"pipeline": None, "error": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup; record the failure instead of raising."""
    try:
        state["pipeline"] = model_module.load()
    except FileNotFoundError as exc:
        state["pipeline"], state["error"] = None, str(exc)
    yield
    state["pipeline"] = None


app = FastAPI(
    title="Sentiment Analysis API",
    version="1.0.0",
    description="TF-IDF + logistic regression sentiment scoring over short text.",
    lifespan=lifespan,
)


class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=5000, examples=["The battery lasts all day."])


class BatchIn(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    label: str
    positive_probability: float
    confidence: float


def _pipeline():
    """Return the loaded pipeline or fail with 503 rather than 500."""
    if state["pipeline"] is None:
        raise HTTPException(
            status_code=503,
            detail=state["error"] or "Model not loaded.",
        )
    return state["pipeline"]


@app.get("/health")
def health():
    """Liveness plus model readiness, so a probe can tell the two apart."""
    ready = state["pipeline"] is not None
    return {
        "status": "ok" if ready else "degraded",
        "model_loaded": ready,
        "detail": None if ready else state["error"],
    }


@app.post("/predict", response_model=Prediction)
def predict_one(payload: TextIn):
    """Score a single string."""
    return model_module.predict(_pipeline(), [payload.text])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(payload: BatchIn):
    """Score up to MAX_BATCH strings in one call.

    Rejects blank-only input explicitly: TF-IDF happily returns an all-zero
    vector for "   " and the model then reports a confident 0.5, which reads
    like a real prediction but is not one.
    """
    if all(not t.strip() for t in payload.texts):
        raise HTTPException(status_code=422, detail="All texts are blank.")
    return model_module.predict(_pipeline(), payload.texts)


@app.get("/model/features")
def features(n: int = 15):
    """Strongest learned terms per class. Useful for spotting a broken model."""
    n = max(1, min(n, 50))
    return model_module.top_features(_pipeline(), n=n)
