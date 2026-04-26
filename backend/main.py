"""FastAPI backend for email spam classification."""

import json
import os
import sys
from contextlib import asynccontextmanager
from typing import Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import METRICS_PATH
from model import classifier


# Load the model once at app startup; do not reload per request.
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        classifier.load()
    except FileNotFoundError as e:
        print(f"[startup] {e}. Run 'python backend/train.py' first.")
    yield


app = FastAPI(
    title="Email Spam Classifier API",
    description="Email spam classification using Logistic Regression + TF-IDF.",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow Streamlit (port 8501) to call this API (port 8000).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class EmailRequest(BaseModel):
    email: str = Field(..., min_length=1)


class EmailBatchRequest(BaseModel):
    emails: List[str] = Field(..., min_length=1, max_length=1000)


class PredictResponse(BaseModel):
    label: str
    probability: float
    details: Dict[str, float]


def _ensure_loaded():
    """Lazy fallback in case startup loading failed."""
    if classifier.is_loaded:
        return
    try:
        classifier.load()
    except FileNotFoundError:
        raise HTTPException(503, "Model not loaded. Run training first.")


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": classifier.is_loaded}


@app.post("/predict", response_model=PredictResponse)
async def predict(req: EmailRequest):
    _ensure_loaded()
    return classifier.predict(req.email)


@app.post("/predict/batch")
async def predict_batch(req: EmailBatchRequest):
    _ensure_loaded()
    return {"results": classifier.predict_batch(req.emails)}


@app.get("/metrics")
async def get_metrics():
    if not os.path.isfile(METRICS_PATH):
        raise HTTPException(404, "No metrics found.")
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)
