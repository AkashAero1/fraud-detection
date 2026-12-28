"""Metrics for rare-event detection, cost-based decisions and bootstrap intervals.

Why these and not accuracy or ROC-AUC: with 3.5% fraud, always saying "legit" is 96.5%
accurate, and ROC-AUC can look great while most alerts are false.
Convention: a transaction is FLAGGED (sent to review) when its score >= threshold.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


# ---------- ranking quality (no threshold needed) ----------

def pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Area under the precision-recall curve (average precision).

    A random model scores about the fraud rate (~0.035 here), not 0.5.
    """
    return float(average_precision_score(y, p))


def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p))


def recall_at_precision(y: np.ndarray, p: np.ndarray, min_precision: float) -> tuple[float, float]:
    """Best recall reachable while precision stays >= min_precision, and its threshold.

    Returns (0.0, inf) if that precision is never reached.
    """
    precision, recall, thresholds = precision_recall_curve(y, p)
    # precision/recall have one more entry than thresholds (the final point has no threshold)
    ok = precision[:-1] >= min_precision
    if not ok.any():
        return 0.0, float("inf")
    i = np.argmax(np.where(ok, recall[:-1], -1.0))
    return float(recall[i]), float(thresholds[i])


# ---------- decisions at a threshold ----------

def confusion(y: np.ndarray, flag: np.ndarray) -> dict[str, int]:
    y = y.astype(bool)
    flag = flag.astype(bool)
    return {
        "tp": int((flag & y).sum()), "fp": int((flag & ~y).sum()),
        "fn": int((~flag & y).sum()), "tn": int((~flag & ~y).sum()),
    }


def total_cost(y: np.ndarray, flag: np.ndarray, amount_inr: np.ndarray, false_alarm_inr: float) -> float:
    """Money lost by a flagging decision.

    missed fraud (not flagged, is fraud)  -> we lose the transaction amount
    false alarm  (flagged, is legit)      -> a fixed cost: reviewer time + an annoyed customer
    caught fraud and correctly approved legit transactions cost nothing in this simple model.
    """
    y = y.astype(bool)
    flag = flag.astype(bool)
    missed = amount_inr[y & ~flag].sum()
    false_alarms = (flag & ~y).sum() * false_alarm_inr
    return float(missed + false_alarms)


def cost_curve(y: np.ndarray, p: np.ndarray, amount_inr: np.ndarray, false_alarm_inr: float):
    """Total cost for every useful threshold, computed in one pass.

    Sort by score (highest first). Flagging the top k rows costs
      (fraud amount NOT in the top k) + false_alarm_inr * (legit rows in the top k).
    We only cut between different scores, so tied scores are always flagged together.
    Returns (thresholds, costs); threshold = inf means "flag nothing".
    """
    order = np.argsort(-p, kind="stable")
    ps, ys, amts = p[order], y[order].astype(bool), amount_inr[order]
    fraud_amt_caught = np.cumsum(np.where(ys, amts, 0.0))
    legit_flagged = np.cumsum(~ys)
    total_fraud_amt = fraud_amt_caught[-1]
    last_of_tie = np.r_[ps[1:] != ps[:-1], True]
    k_cost = (total_fraud_amt - fraud_amt_caught) + false_alarm_inr * legit_flagged
    thresholds = np.r_[np.inf, ps[last_of_tie]]
    costs = np.r_[total_fraud_amt, k_cost[last_of_tie]]
    return thresholds, costs


def best_threshold(y, p, amount_inr, false_alarm_inr) -> float:
    """The single threshold with the lowest total cost on (y, p)."""
    thresholds, costs = cost_curve(y, p, amount_inr, false_alarm_inr)
    return float(thresholds[np.argmin(costs)])


def expected_cost_flags(p_calibrated: np.ndarray, amount_inr: np.ndarray, false_alarm_inr: float) -> np.ndarray:
    """Flag when the expected loss of approving beats the expected cost of reviewing.

    approve: expected loss = p * amount        review: expected cost = (1 - p) * false_alarm
    So flag when p * amount > (1 - p) * false_alarm. Needs CALIBRATED probabilities:
    if p is inflated, this rule flags far too much.
    """
    return p_calibrated * amount_inr > (1 - p_calibrated) * false_alarm_inr


# ---------- bootstrap confidence intervals ----------

def bootstrap(
    stat: Callable[..., float],
    arrays: dict[str, np.ndarray],
    n_boot: int = 1_000,
    groups: np.ndarray | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Recompute `stat(**arrays)` on n_boot resamples; returns all n_boot values.

    groups=None resamples rows. With groups (e.g. card ids) whole groups are resampled,
    which is more honest here: fraud comes in clusters per card, so rows are not
    independent, and a row bootstrap gives intervals that are too narrow.
    """
    rng = np.random.default_rng(seed)
    n = len(next(iter(arrays.values())))
    if groups is None:
        samples = (rng.integers(0, n, n) for _ in range(n_boot))
    else:
        order = np.argsort(groups, kind="stable")
        _, starts, sizes = np.unique(groups[order], return_index=True, return_counts=True)
        n_groups = len(starts)

        def one():
            g = rng.integers(0, n_groups, n_groups)
            st, sz = starts[g], sizes[g]
            # expand each chosen group into its row positions
            offsets = np.repeat(st - np.cumsum(np.r_[0, sz[:-1]]), sz)
            return order[np.arange(sz.sum()) + offsets]

        samples = (one() for _ in range(n_boot))
    return np.array([stat(**{k: v[idx] for k, v in arrays.items()}) for idx in samples])


def interval(values: np.ndarray, point: float, level: float = 0.95) -> dict[str, float]:
    lo, hi = np.percentile(values, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return {"value": float(point), "ci_low": float(lo), "ci_high": float(hi)}
