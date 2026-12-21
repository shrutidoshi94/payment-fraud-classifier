"""Score a fictional payment with the frozen ensemble and supplied past-only history."""

import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import lightgbm as lgb
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from src.benchmark_features import BENCHMARK_V_COLUMNS, benchmark_pair
from src.tree_experiment import prepare_pair

BUNDLE = Path(os.environ.get("FRAUD_ENSEMBLE_PATH", "artifacts/ensemble_serving"))
app = FastAPI(title="Payment fraud ensemble demo", version="1.0.0")
PROTECTED = {"TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "isFraud"}


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: Annotated[int, Field(ge=0, le=2**53 - 1)]
    elapsed_seconds: Annotated[int, Field(ge=0, le=2**53 - 1)]
    amount: Annotated[FiniteFloat, Field(gt=0, le=1_000_000)]
    product_code: Literal["C", "H", "R", "S", "W"]
    features: Annotated[dict[str, FiniteFloat | str | None], Field(max_length=450)] = Field(default_factory=dict)

    def record(self) -> dict:
        return {
            **self.features,
            "TransactionID": self.transaction_id,
            "TransactionDT": self.elapsed_seconds,
            "TransactionAmt": self.amount,
            "ProductCD": self.product_code,
        }


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payment: Transaction
    earlier_history: Annotated[list[Transaction], Field(max_length=250)]

    @model_validator(mode="after")
    def validate_history(self):
        if any(row.elapsed_seconds >= self.payment.elapsed_seconds for row in self.earlier_history):
            raise ValueError("History timestamps must strictly precede the payment timestamp.")
        ids = {row.transaction_id for row in self.earlier_history}
        if self.payment.transaction_id in ids or len(ids) != len(self.earlier_history):
            raise ValueError("Payment and history transaction IDs must be unique.")
        for row in [self.payment, *self.earlier_history]:
            if PROTECTED.intersection(row.features):
                raise ValueError("Feature overrides and fraud labels are disallowed.")
            if any(isinstance(value, str) and len(value) > 256 for value in row.features.values()):
                raise ValueError("Text feature values must be at most 256 characters.")
        return self


@lru_cache(maxsize=1)
def load_bundle():
    try:
        manifest = json.loads((BUNDLE / "manifest.json").read_text())
    except FileNotFoundError as error:
        raise HTTPException(503, "Ensemble model bundle is unavailable.") from error
    lightgbm = lgb.Booster(model_file=str(BUNDLE / "lightgbm.txt"))
    xgboost = xgb.XGBClassifier(n_jobs=1)
    xgboost.load_model(BUNDLE / "xgboost.ubj")
    xgboost.set_params(n_jobs=1, device="cpu")
    return manifest, lightgbm, xgboost


def frame(rows: list[Transaction], schema: dict[str, str]) -> pd.DataFrame:
    records = [row.record() for row in rows]
    unknown = set().union(*(record.keys() for record in records)) - schema.keys()
    if unknown:
        raise HTTPException(422, f"Unknown raw feature: {min(unknown)}")
    result = pd.DataFrame.from_records(records, columns=list(schema))
    for column, dtype in schema.items():
        if dtype == "object":
            if not all(isinstance(value, str) for value in result[column].dropna()):
                raise HTTPException(422, f"{column} must be text.")
            result[column] = result[column].astype("string")
        else:
            if any(isinstance(value, str) for value in result[column].dropna()):
                raise HTTPException(422, f"{column} must be numeric.")
            numeric = pd.to_numeric(result[column])
            if numeric.abs().gt(float("3.4e38")).any():
                raise HTTPException(422, f"{column} exceeds the supported numeric range.")
            result[column] = numeric.astype(dtype if not numeric.isna().any() else "float64")
    result["has_identity"] = result["has_identity"].fillna(0)
    return result


def matrices(request: Request, manifest: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    if request.payment.elapsed_seconds <= manifest["training_cutoff"]:
        raise HTTPException(422, "Payment timestamp must follow the frozen training period.")
    history = frame(request.earlier_history, manifest["schema"])
    payment = frame([request.payment], manifest["schema"])
    components = manifest["components"]
    _, light = prepare_pair(history, payment, "history", statistics=components["LightGBM"]["statistics"])
    compact = [c for c in history if not (c.startswith("V") and c[1:].isdigit())
               or int(c[1:]) in BENCHMARK_V_COLUMNS]
    _, boost = benchmark_pair(history[compact], payment[compact],
                              statistics=components["XGBoost"]["statistics"])
    if (list(light) != components["LightGBM"]["features"]
            or list(boost) != components["XGBoost"]["features"]):
        raise RuntimeError("Serving feature schema differs from training.")
    return light, boost


@app.get("/", include_in_schema=False)
def ensemble_form() -> FileResponse:
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/health")
def health() -> dict:
    manifest, _, _ = load_bundle()
    return {"status": "ok", "model": manifest["model"]}


@app.get("/example")
def example() -> dict:
    manifest, _, _ = load_bundle()
    cutoff = manifest["training_cutoff"]
    return {
        "payment": {"transaction_id": 2, "elapsed_seconds": cutoff + 86400, "amount": 125,
                    "product_code": "W", "features": {"card1": 12345, "addr1": 111, "D1": 7}},
        "earlier_history": [
            {"transaction_id": 1, "elapsed_seconds": cutoff - 86400, "amount": 80,
             "product_code": "W", "features": {"card1": 12345, "addr1": 111, "D1": 5}},
        ],
    }


@app.post("/predict")
def predict_ensemble(request: Request) -> dict:
    manifest, lgbm, booster = load_bundle()
    light, boost = matrices(request, manifest)
    score = (float(lgbm.predict(light, num_threads=1)[0]) + float(booster.predict_proba(boost)[0, 1])) / 2
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise RuntimeError("Ensemble produced an invalid score.")
    return {"model": manifest["model"], "fraud_score": score, "history_rows": len(request.earlier_history)}
