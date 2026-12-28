"""FastAPI service: fraud probability, decision and top reasons for one transaction.

Run (after fraud.train and fraud.drift):
    uv run uvicorn fraud.api:app --port 8000
Then open http://127.0.0.1:8000/docs to try it.

Endpoints
    GET  /health  - model name and how many cards/users are in the history store
    POST /score   - score one transaction (raw IEEE-CIS fields; missing fields are fine)
    GET  /drift   - PSI of the most recently scored transactions vs the training data

At start-up the history store is filled with every transaction before the test period
(from data/processed/train.parquet), so per-card features work for test-period
transactions. Set FRAUD_EMPTY_HISTORY=1 to start with an empty store instead.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from fraud.config import TRAIN_PARQUET
from fraud.drift import compare
from fraud.serving import Scorer

MIN_ROWS_FOR_DRIFT = 200
state: dict = {}


def load_scorer() -> Scorer:
    if os.environ.get("FRAUD_EMPTY_HISTORY") == "1" or not TRAIN_PARQUET.exists():
        return Scorer()
    return Scorer.with_history_from_data()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["scorer"] = load_scorer()
    yield
    state.clear()


app = FastAPI(title="Payments fraud scoring", version="0.1.0", lifespan=lifespan)


class ScoreRequest(BaseModel):
    transaction: dict[str, float | int | str | None] = Field(
        ..., description="Raw IEEE-CIS fields. TransactionDT (seconds) and TransactionAmt (USD) are required.",
        examples=[{"TransactionID": 1, "TransactionDT": 13_100_000, "TransactionAmt": 117.0,
                   "ProductCD": "W", "card1": 13926, "card4": "visa", "card6": "credit",
                   "addr1": 315.0, "D1": 14.0, "P_emaildomain": "gmail.com", "C1": 1.0}],
    )
    record: bool = Field(True, description="Add this transaction to the history store after scoring.")

    @field_validator("transaction")
    @classmethod
    def required_fields(cls, txn: dict) -> dict:
        for key in ("TransactionDT", "TransactionAmt"):
            if not isinstance(txn.get(key), (int, float)):
                raise ValueError(f"transaction.{key} is required and must be a number")
        if txn["TransactionAmt"] <= 0:
            raise ValueError("transaction.TransactionAmt must be positive")
        return txn


@app.get("/health")
def health() -> dict:
    s: Scorer = state["scorer"]
    return {
        "status": "ok",
        "model": s.meta["model_name"],
        "trained_at": s.meta["trained_at"],
        "decision_rule": s.policy["name"],
        "cards_in_history": len(s.history.times["card1"]),
        "users_in_history": len(s.history.times["uid"]),
        "scored_since_start": len(s.recent),
    }


@app.post("/score")
def score(req: ScoreRequest) -> dict:
    return state["scorer"].score(req.transaction, record=req.record)


@app.get("/drift")
def drift() -> dict:
    s: Scorer = state["scorer"]
    if s.drift_reference is None:
        raise HTTPException(503, "No drift reference. Run `python -m fraud.drift` first.")
    recent = s.recent_frame()
    if len(recent) < MIN_ROWS_FOR_DRIFT:
        raise HTTPException(409, f"Need at least {MIN_ROWS_FOR_DRIFT} scored transactions, have {len(recent)}.")
    table = compare(s.drift_reference, recent)
    return {
        "compared_rows": len(recent),
        "reference": s.drift_reference["source"],
        "shifted": table.loc[table.status == "shifted", "feature"].tolist(),
        "features": table.round(4).to_dict("records"),
    }
