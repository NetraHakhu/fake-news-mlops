import json
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import Counter, Gauge, Histogram
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from app.drift import DriftMonitor

MODEL_PATH = Path("models/model.joblib")
REFERENCE_PATH = Path("models/reference.json")
STATIC_DIR = Path(__file__).parent / "static"

state = {"model": None, "drift": None, "features": None}

PREDICTIONS = Counter(
    "fakenews_predictions_total", "Predictions served, by label", ["label"]
)
CONFIDENCE = Histogram(
    "fakenews_prediction_confidence",
    "Model confidence of each prediction",
    buckets=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0],
)
INPUT_WORDS = Histogram(
    "fakenews_input_words",
    "Number of words in each request",
    buckets=[10, 25, 50, 100, 200, 400, 800, 1600],
)
DRIFT_SCORE = Gauge("fakenews_drift_score", "Input drift score (1.0 = alert threshold)")
DRIFT_LENGTH = Gauge("fakenews_drift_length_shift", "Shift in average article length vs training")
DRIFT_COVERAGE = Gauge("fakenews_drift_coverage_drop", "Drop in vocabulary coverage vs training")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
        state["model"] = model
        state["features"] = model.named_steps["tfidf"].get_feature_names_out()
        if REFERENCE_PATH.exists():
            reference = json.loads(REFERENCE_PATH.read_text())
            state["drift"] = DriftMonitor(reference, model.named_steps["tfidf"].vocabulary_)
    yield


app = FastAPI(title="Fake News Detector", version="0.4.0", lifespan=lifespan)
Instrumentator().instrument(app).expose(app)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=20, description="News headline and/or article body")


class PredictResponse(BaseModel):
    label: str
    confidence: float
    top_words: list[str] = Field(default_factory=list)


def top_words_for(model, text: str, label_idx: int, n: int = 6) -> list[str]:
    """Words that pushed the model toward its answer (weight x tf-idf value)."""
    vec = model.named_steps["tfidf"]
    coef = model.named_steps["clf"].coef_[0]  # positive = real, negative = fake
    row = vec.transform([text.lower()]).tocoo()
    sign = 1 if label_idx == 1 else -1
    scored = [
        (sign * coef[col] * val, state["features"][col])
        for col, val in zip(row.col, row.data)
    ]
    scored = [s for s in scored if s[0] > 0]
    scored.sort(reverse=True)
    return [word for _, word in scored[:n]]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": state["model"] is not None,
        "drift_monitoring": state["drift"] is not None,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    model = state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run src/train.py first.")
    proba = model.predict_proba([req.text.lower()])[0]  # [P(fake), P(real)]
    idx = int(proba.argmax())
    label = "real" if idx == 1 else "fake"
    confidence = round(float(proba[idx]), 4)

    PREDICTIONS.labels(label=label).inc()
    CONFIDENCE.observe(confidence)
    INPUT_WORDS.observe(len(req.text.split()))

    monitor = state["drift"]
    if monitor is not None:
        result = monitor.update(req.text)
        if result is not None:
            DRIFT_SCORE.set(result["score"])
            DRIFT_LENGTH.set(result["length_shift"])
            DRIFT_COVERAGE.set(result["coverage_drop"])

    return PredictResponse(
        label=label, confidence=confidence, top_words=top_words_for(model, req.text, idx)
    )


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")