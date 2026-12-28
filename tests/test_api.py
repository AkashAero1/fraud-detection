"""End-to-end API checks. Need the Kaggle data and a trained model (fraud.train)."""

import json

import pandas as pd
import pytest

from fraud.config import MODELS, SECONDS_PER_DAY, TEST_START_DAY, TRAIN_PARQUET

pytestmark = pytest.mark.skipif(
    not ((MODELS / "meta.json").exists() and TRAIN_PARQUET.exists()),
    reason="needs the Kaggle data and a trained model",
)


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from fraud.api import app

    with TestClient(app) as c:
        yield c


def first_test_transactions(n: int) -> list[dict]:
    df = pd.read_parquet(TRAIN_PARQUET)
    df = df[df["TransactionDT"] >= TEST_START_DAY * SECONDS_PER_DAY]
    df = df.sort_values("TransactionDT", kind="stable").head(n).drop(columns="isFraud")
    return json.loads(df.to_json(orient="records"))  # NaN -> null, categories -> text


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok"
    assert r["cards_in_history"] > 10_000


def test_score_matches_the_offline_pipeline(client):
    """Same transaction, same history -> the API gives the training pipeline's probability."""
    offline = pd.read_parquet(MODELS / "test_predictions.parquet").set_index("TransactionID")
    for txn in first_test_transactions(50):
        r = client.post("/score", json={"transaction": txn})
        assert r.status_code == 200, r.text
        body = r.json()
        expected = offline.loc[txn["TransactionID"], "p_calibrated"]
        assert body["fraud_probability"] == pytest.approx(expected, abs=1e-6)  # API rounds to 6 decimals
        assert body["decision"] in {"approve", "review"}
        assert all(reason["shap_log_odds"] > 0 for reason in body["top_reasons"])


def test_missing_required_field_is_rejected(client):
    r = client.post("/score", json={"transaction": {"TransactionAmt": 10.0}})
    assert r.status_code == 422


def test_unknown_category_and_missing_fields_still_score(client):
    txn = {"TransactionDT": 15_000_000, "TransactionAmt": 50.0, "ProductCD": "NEW",
           "P_emaildomain": "never-seen.example"}
    r = client.post("/score", json={"transaction": txn, "record": False})
    assert r.status_code == 200
    assert 0.0 <= r.json()["fraud_probability"] <= 1.0


def test_drift_needs_enough_scored_transactions(client):
    assert client.get("/drift").status_code in (409, 503)
