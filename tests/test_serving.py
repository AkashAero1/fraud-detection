"""Online (one-at-a-time) features must equal offline (training) features exactly."""

import numpy as np
import pandas as pd
import pytest

from fraud.config import SECONDS_PER_DAY, TRAIN_PARQUET
from fraud.features import add_features, history_feature_names
from fraud.serving import HISTORY_COLUMNS, HistoryStore
from tests.test_features import random_transactions

COLS = history_feature_names()


def replay(df: pd.DataFrame, store: HistoryStore) -> pd.DataFrame:
    """Score each row in time order, then add it to the history (what the API does)."""
    rows = []
    for rec in df.sort_values("TransactionDT", kind="stable").to_dict("records"):
        rows.append({"TransactionID": rec["TransactionID"], **store.features(rec)})
        store.add(rec)
    return pd.DataFrame(rows).set_index("TransactionID")


def assert_same(offline: pd.DataFrame, online: pd.DataFrame):
    """Bit-for-bit equal (NaN where NaN). "Close enough" is not enough: a value a hair
    away from a tree's split threshold can take the other branch."""
    offline = offline.loc[online.index, COLS].astype(float)
    online = online[COLS].astype(float)
    np.testing.assert_array_equal(online.to_numpy(), offline.to_numpy())


def test_online_equals_offline_on_synthetic_data():
    df = random_transactions(n=2_000)
    offline = add_features(df).set_index("TransactionID")
    assert_same(offline, replay(df, HistoryStore()))


@pytest.mark.skipif(not TRAIN_PARQUET.exists(), reason="needs the Kaggle data")
def test_online_equals_offline_on_real_data():
    cols = ["TransactionID", "isFraud", "R_emaildomain"] + HISTORY_COLUMNS
    df = pd.read_parquet(TRAIN_PARQUET, columns=cols)
    df = df[df["TransactionDT"] < 70 * SECONDS_PER_DAY]
    offline = add_features(df).set_index("TransactionID")
    cutoff = 60 * SECONDS_PER_DAY
    store = HistoryStore.from_frame(df[df["TransactionDT"] < cutoff])
    later = df[df["TransactionDT"] >= cutoff].head(3_000)
    assert_same(offline, replay(later, store))
