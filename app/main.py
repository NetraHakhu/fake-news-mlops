from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

MODEL_PATH = Path("models/model.joblib")
STATIC_DIR = Path(__file__).parent / "static"

state = {"model": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        state["model"] = joblib.load(MODEL_PATH)
    yield


app = FastAPI(title="Fake News Detector", version="0.1.0", lifespan=lifespan)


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
    return PredictResponse(label="real" if idx == 1 else "fake", confidence=round(float(proba[idx]), 4))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")