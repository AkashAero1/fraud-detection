"""Metric, cost and calibration helpers on hand-checkable inputs."""

import numpy as np
import pytest

from fraud.calibration import PlattCalibrator, ece
from fraud.metrics import (
    best_threshold, bootstrap, cost_curve, expected_cost_flags, pr_auc,
    recall_at_precision, total_cost,
)

# 6 transactions, scores high to low. Fraud at positions 0, 1, 3.
Y = np.array([1, 1, 0, 1, 0, 0])
P = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1])
AMT = np.array([1000.0, 50.0, 70.0, 5000.0, 30.0, 20.0])


def test_recall_at_precision():
    # flag top 2: precision 1.0, recall 2/3. flag top 4: precision 3/4, recall 1.
    assert recall_at_precision(Y, P, 0.9) == (pytest.approx(2 / 3), 0.8)
    assert recall_at_precision(Y, P, 0.75) == (pytest.approx(1.0), 0.6)
    assert recall_at_precision(np.array([0, 1]), np.array([0.9, 0.1]), 0.99)[0] == 0.0


def test_pr_auc_of_a_perfect_ranking_is_one():
    assert pr_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0


def test_total_cost():
    flag = P >= 0.7  # flags 0,1,2 -> misses fraud at 3 (5000), one false alarm (row 2)
    assert total_cost(Y, flag, AMT, false_alarm_inr=100) == 5000 + 100


def test_cost_curve_matches_total_cost_at_every_threshold():
    thresholds, costs = cost_curve(Y, P, AMT, false_alarm_inr=100)
    for t, c in zip(thresholds, costs):
        assert c == total_cost(Y, P >= t, AMT, 100)
    # flag down to 0.6: catch all fraud, 1 false alarm = 100 -> cheapest
    assert best_threshold(Y, P, AMT, 100) == 0.6


def test_ties_are_flagged_together():
    y = np.array([1, 0, 0])
    p = np.array([0.5, 0.5, 0.1])
    thresholds, _ = cost_curve(y, p, np.array([10.0, 10.0, 10.0]), 1.0)
    assert list(thresholds) == [np.inf, 0.5, 0.1]


def test_expected_cost_rule():
    # p * amount > (1 - p) * fa ; with fa = 100:
    p = np.array([0.5, 0.5, 0.01])
    amt = np.array([101.0, 99.0, 20_000.0])
    assert expected_cost_flags(p, amt, 100).tolist() == [True, False, True]


def test_bootstrap_row_and_group():
    x = np.arange(100, dtype=float)
    rows = bootstrap(lambda x: x.mean(), {"x": x}, n_boot=200, seed=1)
    assert rows.shape == (200,) and 40 < rows.mean() < 60
    # with one group per value, a group bootstrap is just a row bootstrap of the groups
    groups = np.repeat(np.arange(10), 10)  # 10 groups of 10 rows
    g = bootstrap(lambda x: float(len(x)), {"x": x}, n_boot=50, groups=groups, seed=1)
    assert (g == 100).all()  # 10 groups x 10 rows each, every time
    g_mean = bootstrap(lambda x: x.mean(), {"x": x}, n_boot=500, groups=groups, seed=1)
    assert g_mean.std() > rows.std()  # clustered data -> wider interval


def test_platt_calibration_fixes_inflated_probabilities():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0, 0.2, 50_000)
    y = (rng.uniform(size=true_p.size) < true_p).astype(int)
    inflated = np.clip(true_p * 4, 0, 0.99)  # what class weights do, roughly
    cal = PlattCalibrator().fit(inflated, y)
    assert ece(y, cal.predict(inflated)) < ece(y, inflated) / 5
    # monotonic: ranking unchanged
    assert pr_auc(y, cal.predict(inflated)) == pytest.approx(pr_auc(y, inflated))
