"""Calibration: do predicted probabilities match how often fraud really happens?

A model is calibrated if, among transactions it scores 0.2, about 20% are fraud.
Class weights and resampling break this (the model was trained as if fraud were common),
so we fit a small correction on the validation period: Platt scaling, i.e. a logistic
regression on the model's log-odds. It is monotonic, so the ranking (and PR-AUC) stays the
same; only the probability values move.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

_EPS = 1e-7


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


class PlattCalibrator:
    """p_calibrated = sigmoid(a * logit(p_raw) + b). Two numbers, easy to save and serve."""

    def __init__(self, a: float = 1.0, b: float = 0.0):
        self.a, self.b = float(a), float(b)

    def fit(self, p_raw: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        lr = LogisticRegression(alpha=1e-6, max_iter=1000)  # almost no regularisation
        lr.fit(_logit(p_raw).reshape(-1, 1), y)
        self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def predict(self, p_raw: np.ndarray) -> np.ndarray:
        z = self.a * _logit(np.asarray(p_raw, dtype=np.float64)) + self.b
        return 1 / (1 + np.exp(-z))

    def to_dict(self) -> dict:
        return {"method": "platt", "a": self.a, "b": self.b}

    @classmethod
    def from_dict(cls, d: dict) -> "PlattCalibrator":
        return cls(d["a"], d["b"])


def brier(y: np.ndarray, p: np.ndarray) -> float:
    """Mean squared error of the probabilities. Lower is better."""
    return float(brier_score_loss(y, p))


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Equal-count bins by predicted probability: mean prediction vs real fraud rate."""
    bins = pd.qcut(p, q=n_bins, duplicates="drop")
    t = pd.DataFrame({"p": p, "y": y}).groupby(bins, observed=True).agg(
        predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
    return t.reset_index(drop=True)


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error: average |predicted - observed| over equal-count bins."""
    t = reliability_table(y, p, n_bins)
    return float((t["n"] * (t["predicted"] - t["observed"]).abs()).sum() / t["n"].sum())
