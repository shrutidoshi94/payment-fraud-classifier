"""Serve the two-feature fraud baseline through a browser and JSON API."""

import json
import math
import os
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

HERE = Path(__file__).resolve().parent
MODEL = Path(os.environ.get("FRAUD_MODEL_PATH", HERE / "model.json"))
app = FastAPI(title="Payment fraud demo", version="1.0.0")


class Payment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    amount: Annotated[FiniteFloat, Field(gt=0)]
    product_code: Literal["C", "H", "R", "S", "W"]


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payments: Annotated[list[Payment], Field(min_length=1, max_length=100)]


class Score(BaseModel):
    fraud_score: float


class Predictions(BaseModel):
    model: str
    predictions: list[Score]


def load_model() -> dict:
    try:
        return json.loads(MODEL.read_text())
    except FileNotFoundError as exc:
        raise HTTPException(503, "Scoring model is unavailable.") from exc


def score_payment(model: dict, amount: float, product_code: str) -> float:
    logit = (model["intercept"] + model["product_weights"][product_code]
             + model["amount_weight"] * ((amount - model["amount_mean"]) / model["amount_scale"]))
    exp = math.exp(-abs(logit))
    return 1 / (1 + exp) if logit >= 0 else exp / (1 + exp)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(HERE / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    model = load_model()
    return {"status": "ok", "model": model["model"]}


@app.post("/predict")
def predict(batch: Batch) -> Predictions:
    model = load_model()
    return Predictions(
        model=model["model"],
        predictions=[
            Score(fraud_score=score_payment(model, payment.amount, payment.product_code))
            for payment in batch.payments
        ],
    )
