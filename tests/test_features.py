"""The history features are correct, use only the past, and never use labels."""

import numpy as np
import pandas as pd
import pytest

from fraud.features import add_features, history_feature_names

DAY = 86_400


def tiny() -> pd.DataFrame:
    """Hand-checkable example. Card 1 has rows A, B, C, E, G; card 2 has D."""
    rows = [
        # id, card1, t,            amt,  email
        ("A", 1, 0,              10.0, "gmail.com"),
        ("B", 1, 1_800,          20.0, "gmail.com"),
        ("C", 1, 1_800,          30.0, "yahoo.com"),   # same second as B
        ("D", 2, 1_800,          99.0, "gmail.com"),
        ("E", 1, 3 * DAY,        40.0, "gmail.com"),
        ("G", 1, 4 * DAY,        50.0, None),          # exactly 1 day after E
    ]
    df = pd.DataFrame(rows, columns=["TransactionID", "card1", "TransactionDT", "TransactionAmt",
                                     "P_emaildomain"])
    df["addr1"] = 100.0
    df["D1"] = df["TransactionDT"] / DAY  # everyone "started" on day 0 -> one uid per card
    df["R_emaildomain"] = None
    df["isFraud"] = 0
    return df


def feats(df):
    return add_features(df).set_index("TransactionID")


def test_hand_computed_card_history():
    f = feats(tiny())
    # A: first ever transaction of card 1 -> no history
    assert f.loc["A", "card1_cnt_30d"] == 0
    assert np.isnan(f.loc["A", "card1_amt_mean_30d"])
    assert np.isnan(f.loc["A", "card1_secs_since_prev"])
    assert f.loc["A", "card1_email_new"] == 1
    # B and C happen in the same second: each sees only A (strictly earlier), not each other
    for row in ("B", "C"):
        assert f.loc[row, "card1_cnt_1h"] == 1
        assert f.loc[row, "card1_amt_mean_30d"] == 10.0
        assert f.loc[row, "card1_secs_since_prev"] == 1_800
    assert f.loc["B", "card1_amt_ratio_30d"] == 2.0
    assert f.loc["B", "card1_email_new"] == 0   # gmail seen with card 1 before (A)
    assert f.loc["C", "card1_email_new"] == 1   # first yahoo for card 1
    # D: other card, no history even though card 1 had activity
    assert f.loc["D", "card1_cnt_30d"] == 0
    # E: 3 days later; A, B, C are in the 7-day window but not the 1-day window
    assert f.loc["E", "card1_cnt_1d"] == 0
    assert f.loc["E", "card1_cnt_7d"] == 3
    assert f.loc["E", "card1_amt_mean_30d"] == pytest.approx(20.0)
    assert f.loc["E", "card1_secs_since_prev"] == 3 * DAY - 1_800
    # G: exactly one day after E -> the window's far edge is inclusive
    assert f.loc["G", "card1_cnt_1d"] == 1
    assert np.isnan(f.loc["G", "card1_email_new"])  # missing email -> unknown, not "new"
    # uid matches card1 here (same addr1 and start day for every row of card 1)
    assert f.loc["E", "uid_cnt_7d"] == 3


def random_transactions(n=3_000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.sort(rng.integers(0, 60 * DAY, n))
    df = pd.DataFrame({
        "TransactionID": np.arange(n),
        "TransactionDT": t,
        "TransactionAmt": rng.gamma(2, 50, n).round(2),
        "card1": rng.integers(1, 80, n),
        "addr1": rng.choice([100.0, 200.0, np.nan], n, p=[0.6, 0.3, 0.1]),
        "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", None], n),
        "R_emaildomain": rng.choice(["gmail.com", None], n),
        "isFraud": rng.integers(0, 2, n),
    })
    df["D1"] = np.floor(t / DAY) - rng.integers(0, 5, n)  # several start days per card
    return df


def test_features_never_look_into_the_future():
    df = random_transactions()
    cutoff = df["TransactionDT"].quantile(0.5)
    full = feats(df)
    past_only = feats(df[df["TransactionDT"] <= cutoff])
    cols = history_feature_names()
    pd.testing.assert_frame_equal(full.loc[past_only.index, cols], past_only[cols])


def test_features_ignore_the_labels():
    df = random_transactions()
    flipped = df.assign(isFraud=1 - df["isFraud"])
    cols = history_feature_names()
    pd.testing.assert_frame_equal(feats(df)[cols], feats(flipped)[cols])


def test_row_order_does_not_matter():
    df = random_transactions()
    shuffled = df.sample(frac=1, random_state=1)
    cols = history_feature_names()
    pd.testing.assert_frame_equal(feats(df)[cols], feats(shuffled).loc[feats(df).index, cols])


def test_missing_entity_gives_missing_uid_features():
    df = random_transactions()
    f = add_features(df)
    no_addr = df["addr1"].isna().to_numpy()
    assert f.loc[no_addr, "uid_cnt_30d"].isna().all()
    assert f.loc[~no_addr, "uid_cnt_30d"].notna().all()
    assert f["card1_cnt_30d"].notna().all()  # card1 is never missing
