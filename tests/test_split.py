"""Tests for fraud.split.time_split. They fail until time_split is written."""

import numpy as np
import pandas as pd
import pytest

from fraud.split import time_split

DAY = 86_400


def make_df(days) -> pd.DataFrame:
    """One transaction per given day (fractions allowed), deliberately shuffled."""
    dt = (np.asarray(days, dtype=float) * DAY).astype(int)
    df = pd.DataFrame({"TransactionID": np.arange(len(dt)), "TransactionDT": dt, "isFraud": 0})
    return df.sample(frac=1, random_state=0).reset_index(drop=True)


def test_parts_are_in_time_order_and_do_not_overlap():
    s = time_split(make_df(np.linspace(1, 182.9, 1000)), 121, 151)
    assert s.train["TransactionDT"].max() < s.valid["TransactionDT"].min()
    assert s.valid["TransactionDT"].max() < s.test["TransactionDT"].min()
    train, valid, test = (set(p["TransactionID"]) for p in (s.train, s.valid, s.test))
    assert not (train & valid) and not (valid & test) and not (train & test)


def test_every_row_is_used_when_there_is_no_gap():
    df = make_df(np.linspace(1, 182.9, 1000))
    s = time_split(df, 121, 151)
    assert len(s.train) + len(s.valid) + len(s.test) == len(df)


def test_a_row_on_the_boundary_goes_to_the_later_part():
    s = time_split(make_df([120.999, 121.0, 150.999, 151.0]), 121, 151)
    assert (s.train["TransactionDT"] / DAY).round(3).tolist() == [120.999]
    assert (s.valid["TransactionDT"] / DAY).round(3).tolist() == [121.0, 150.999]
    assert (s.test["TransactionDT"] / DAY).round(3).tolist() == [151.0]


def test_gap_drops_rows_just_before_each_boundary():
    s = time_split(make_df([110.5, 115.0, 118.0, 125.0, 147.0, 152.0]), 121, 151, gap_days=7)
    # train stops before day 114, valid stops before day 144
    assert (s.train["TransactionDT"] // DAY).tolist() == [110]
    assert (s.valid["TransactionDT"] // DAY).tolist() == [125]
    assert (s.test["TransactionDT"] // DAY).tolist() == [152]


def test_each_part_is_sorted_with_a_fresh_index():
    s = time_split(make_df(np.linspace(1, 182.9, 500)), 121, 151)
    for part in (s.train, s.valid, s.test):
        assert part["TransactionDT"].is_monotonic_increasing
        assert part.index.tolist() == list(range(len(part)))


def test_input_is_not_changed():
    df = make_df(np.linspace(1, 182.9, 200))
    before = df.copy()
    time_split(df, 121, 151)
    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize("valid_start, test_start, gap", [
    (151, 121, 0),   # backwards
    (121, 121, 0),   # empty validation period
    (121, 151, 30),  # gap swallows the whole validation period
    (121, 151, -1),  # negative gap
])
def test_bad_settings_raise(valid_start, test_start, gap):
    with pytest.raises(ValueError):
        time_split(make_df([1, 100, 160]), valid_start, test_start, gap_days=gap)
