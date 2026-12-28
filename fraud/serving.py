"""Score one transaction at a time, exactly the way training saw the data.

The hard part of serving a model with history features is giving it the same history
features it was trained with. HistoryStore keeps each card's and user's past
(time, amount) pairs and the first time each (card, email) and (card, address) pair was
seen, and computes features with the same "strictly earlier" rule as fraud/features.py.
tests/test_serving.py replays transactions through the store and checks the numbers
match the offline (training) features exactly: no training/serving skew.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from fraud.calibration import PlattCalibrator
from fraud.config import MODELS, SECONDS_PER_DAY, TRAIN_PARQUET
from fraud.features import (
    ENTITIES, MEAN_WINDOW, NOVELTY_PAIRS, WINDOWS, basic_features, history_feature_names,
    to_milli,
)
from fraud.reasons import describe
from fraud.reviewer_note import reviewer_note

HISTORY_COLUMNS = ["TransactionDT", "TransactionAmt", "card1", "addr1", "D1", "P_emaildomain"]


def _num(x):
    """JSON / pandas value -> float, or None if missing."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def _text(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return str(x)


def entity_keys(txn: dict) -> dict[str, tuple | None]:
    """The key of each entity and novelty pair for one transaction (None = unknown)."""
    t = _num(txn.get("TransactionDT"))
    card1, addr1, d1 = _num(txn.get("card1")), _num(txn.get("addr1")), _num(txn.get("D1"))
    email = _text(txn.get("P_emaildomain"))
    start = math.floor(t / SECONDS_PER_DAY - d1) if (t is not None and d1 is not None) else None
    return {
        "card1": (card1,) if card1 is not None else None,
        "uid": (card1, addr1, float(start)) if None not in (card1, addr1, start) else None,
        "card1_email_new": (card1, email) if None not in (card1, email) else None,
        "card1_addr_new": (card1, addr1) if None not in (card1, addr1) else None,
    }


class HistoryStore:
    def __init__(self) -> None:
        self.times = {e: defaultdict(list) for e in ENTITIES}
        self.amounts = {e: defaultdict(list) for e in ENTITIES}
        self.first_seen: dict[str, dict] = {name: {} for name in NOVELTY_PAIRS}

    def add(self, txn: dict) -> None:
        t = int(_num(txn["TransactionDT"]))
        amt = float(_num(txn["TransactionAmt"]))
        keys = entity_keys(txn)
        for e in ENTITIES:
            if keys[e] is None:
                continue
            times, amts = self.times[e][keys[e]], self.amounts[e][keys[e]]
            i = bisect_right(times, t)  # keeps lists sorted even if events arrive late
            times.insert(i, t)
            amts.insert(i, int(to_milli(amt)))  # integer thousandths, as in training
        for name in NOVELTY_PAIRS:
            k = keys[name]
            if k is not None:
                seen = self.first_seen[name]
                seen[k] = min(seen.get(k, t), t)

    def features(self, txn: dict) -> dict[str, float]:
        t = int(_num(txn["TransactionDT"]))
        amt = float(_num(txn["TransactionAmt"]))
        keys = entity_keys(txn)
        out: dict[str, float] = {}
        for e in ENTITIES:
            names = ([f"{e}_cnt_{w}" for w in WINDOWS]
                     + [f"{e}_amt_mean_{MEAN_WINDOW}", f"{e}_amt_ratio_{MEAN_WINDOW}",
                        f"{e}_secs_since_prev"])
            if keys[e] is None:
                out.update({n: np.nan for n in names})
                continue
            times = self.times[e].get(keys[e], [])
            amts = self.amounts[e].get(keys[e], [])
            hi = bisect_left(times, t)  # strictly earlier than t
            for w, secs in WINDOWS.items():
                lo = bisect_left(times, t - secs)
                out[f"{e}_cnt_{w}"] = float(hi - lo)
                if w == MEAN_WINDOW:
                    # same arithmetic as features._past_only: exact int sum / 1000 / count
                    mean = (sum(amts[lo:hi]) / 1000.0 / float(hi - lo)) if hi > lo else np.nan
                    out[f"{e}_amt_mean_{w}"] = mean
                    out[f"{e}_amt_ratio_{w}"] = amt / mean if hi > lo else np.nan
            out[f"{e}_secs_since_prev"] = float(t - times[hi - 1]) if hi > 0 else np.nan
        for name in NOVELTY_PAIRS:
            k = keys[name]
            if k is None:
                out[name] = np.nan
            else:
                first = self.first_seen[name].get(k)
                out[name] = 0.0 if (first is not None and first < t) else 1.0
        return {n: out[n] for n in history_feature_names()}

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> "HistoryStore":
        store = cls()
        for rec in df[HISTORY_COLUMNS].sort_values("TransactionDT", kind="stable").to_dict("records"):
            store.add(rec)
        return store


class Scorer:
    """Loads the trained model + metadata and scores raw transactions."""

    def __init__(self, models_dir: Path = MODELS, history: HistoryStore | None = None,
                 recent_size: int = 5_000) -> None:
        self.meta = json.loads((models_dir / "meta.json").read_text())
        self.booster = lgb.Booster(model_file=str(models_dir / "lgbm.txt"))
        self.calibrator = PlattCalibrator.from_dict(self.meta["calibrator"])
        self.features = self.meta["features"]
        self.cat_levels = self.meta["categorical_levels"]
        self.level_sets = {c: set(v) for c, v in self.cat_levels.items()}
        self.float32_columns = set(self.meta.get("float32_features", []))
        self.policy = self.meta["policy"]
        self.history = history or HistoryStore()
        self.recent: deque = deque(maxlen=recent_size)
        ref_path = models_dir / "drift_reference.json"
        self.drift_reference = json.loads(ref_path.read_text()) if ref_path.exists() else None

    @classmethod
    def with_history_from_data(cls, models_dir: Path = MODELS, parquet: Path = TRAIN_PARQUET) -> "Scorer":
        """Start with every transaction before the test period in the history store."""
        meta = json.loads((models_dir / "meta.json").read_text())
        until = meta["history_until_day"] * SECONDS_PER_DAY
        hist = pd.read_parquet(parquet, columns=HISTORY_COLUMNS)
        return cls(models_dir, HistoryStore.from_frame(hist[hist["TransactionDT"] < until]))

    def feature_frame(self, txn: dict) -> pd.DataFrame:
        raw = pd.DataFrame([{c: txn.get(c) for c in
                             set(self.features) | {"TransactionDT", "P_emaildomain", "R_emaildomain"}}])
        raw["TransactionDT"] = raw["TransactionDT"].astype(np.int64)
        raw["TransactionAmt"] = raw["TransactionAmt"].astype(np.float64)
        row = {**raw.iloc[0].to_dict(), **basic_features(raw).iloc[0].to_dict(),
               **self.history.features(txn)}
        x = pd.DataFrame([{c: row.get(c) for c in self.features}])
        for c in self.features:
            if c in self.cat_levels:
                v = _text(x.at[0, c])
                if v not in self.level_sets[c]:
                    v = None  # unseen category -> treated as missing, as LightGBM would
                x[c] = pd.Categorical([v], categories=self.cat_levels[c])
            else:
                v = pd.to_numeric(x[c], errors="coerce")
                if c in self.float32_columns:
                    # training stored this column as float32: round the same way, or a value
                    # sitting exactly on a split threshold can go down the other branch
                    v = v.astype(np.float32)
                x[c] = v.astype(np.float64)
        return x

    def decide(self, p: float, amount_usd: float) -> tuple[bool, str]:
        pol = self.policy
        if pol["name"] == "expected-cost rule":
            amount_inr = amount_usd * pol["usd_to_inr"]
            flag = p * amount_inr > (1 - p) * pol["false_alarm_cost_inr"]
            why = (f"expected fraud loss ₹{p * amount_inr:,.0f} vs expected false-alarm cost "
                   f"₹{(1 - p) * pol['false_alarm_cost_inr']:,.0f}")
        else:
            flag = p >= pol["threshold"]
            why = f"probability {p:.3f} vs threshold {pol['threshold']:.3f}"
        return bool(flag), why

    def score(self, txn: dict, record: bool = True, n_reasons: int = 3) -> dict:
        x = self.feature_frame(txn)
        p_raw = float(self.booster.predict(x)[0])
        p = float(self.calibrator.predict(np.array([p_raw]))[0])
        flag, why = self.decide(p, float(txn["TransactionAmt"]))
        contrib = self.booster.predict(x, pred_contrib=True)[0][:-1]  # last value = baseline
        order = np.argsort(-contrib)
        reasons = []
        for i in order[:n_reasons]:
            if contrib[i] <= 0:
                break
            f = self.features[i]
            v = x.at[0, f]
            reasons.append({
                "feature": f,
                "description": describe(f),
                "value": None if pd.isna(v) else (v if isinstance(v, str) else float(v)),
                "shap_log_odds": round(float(contrib[i]), 4),
            })
        if record:
            self.history.add(txn)
            self.recent.append(x.iloc[0])
        result = {
            "transaction_id": txn.get("TransactionID"),
            "fraud_probability": round(p, 6),
            "decision": "review" if flag else "approve",
            "decision_rule": self.policy["name"],
            "decision_detail": why,
            "top_reasons": reasons,
            "model": self.meta["model_name"],
        }
        # Written after the decision, from its outputs only: it cannot change the decision.
        result["reviewer_note"] = reviewer_note(result, float(txn["TransactionAmt"]),
                                                self.policy["usd_to_inr"])
        return result

    def recent_frame(self) -> pd.DataFrame:
        return pd.DataFrame(list(self.recent))
