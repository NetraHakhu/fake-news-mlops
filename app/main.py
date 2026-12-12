from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

MODEL_PATH = Path("models/model.joblib")
STATIC_DIR = Path(__file__).parent / "static"

state = {"model": None}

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


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        state["model"] = joblib.load(MODEL_PATH)
    yield


app = FastAPI(title="Fake News Detector", version="0.2.0", lifespan=lifespan)
Instrumentator().instrument(app).expose(app)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=20, description="News headline and/or article body")


class PredictResponse(BaseModel):
    label: str
    confidence: float


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": state["model"] is not None}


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

    return PredictResponse(label=label, confidence=confidence)


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")