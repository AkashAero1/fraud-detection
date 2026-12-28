"""Features from each card's and each user's PAST behaviour, computed without leakage.

The one rule:
    a feature for transaction i may use only transactions strictly earlier in time
    (t_j < t_i), and never the labels.

Two "entities" get history features:
    card1 - a card identifier (about 13.5k values; many real cards can share one value)
    uid   - a rebuilt user id: card1 + billing region (addr1) + the day the card was first
            seen (day - D1). D1 is "days since the card's first transaction", so day - D1 is
            constant for one card holder. This trick comes from the competition's
            winning write-up; the data has no user id of its own.

For each entity and each window (1 hour, 1 day, 7 days, 30 days) we count earlier
transactions; over 30 days we also take the mean amount and compare this amount with it;
and we measure the seconds since that entity's previous transaction. Two "novelty" flags
say whether this card was ever seen before with this email domain or billing region.

The same logic runs one transaction at a time in fraud/serving.py; a test checks that
both give identical numbers (no training/serving skew).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.config import SECONDS_PER_DAY

WINDOWS = {"1h": 3_600, "1d": SECONDS_PER_DAY, "7d": 7 * SECONDS_PER_DAY, "30d": 30 * SECONDS_PER_DAY}
MEAN_WINDOW = "30d"
ENTITIES = ("card1", "uid")
NOVELTY_PAIRS = {"card1_email_new": ("card1", "P_emaildomain"), "card1_addr_new": ("card1", "addr1")}

# Entity code * _BIG + time gives one sortable key; _BIG must exceed any time + window.
_BIG = np.int64(1) << 36

# Columns that are never model inputs.
NOT_FEATURES = {"TransactionID", "TransactionDT", "isFraud"}


def history_feature_names() -> list[str]:
    names = []
    for e in ENTITIES:
        names += [f"{e}_cnt_{w}" for w in WINDOWS]
        names += [f"{e}_amt_mean_{MEAN_WINDOW}", f"{e}_amt_ratio_{MEAN_WINDOW}", f"{e}_secs_since_prev"]
    names += list(NOVELTY_PAIRS)
    return names


BASIC_FEATURES = ["amt_log", "amt_cents", "hour", "weekday", "email_match"]
ENGINEERED = BASIC_FEATURES + history_feature_names()


# ---------- row-level features (no history needed) ----------

def basic_features(df: pd.DataFrame) -> pd.DataFrame:
    amt = df["TransactionAmt"].astype(np.float64)
    dt = df["TransactionDT"].astype(np.int64)
    p = df["P_emaildomain"].astype("object")
    r = df["R_emaildomain"].astype("object")
    both = p.notna() & r.notna()
    return pd.DataFrame({
        "amt_log": np.log1p(amt),
        "amt_cents": (amt - np.floor(amt)).round(3),
        # Hours and weekdays count from the data's unknown reference time, not local time.
        "hour": (dt // 3_600) % 24,
        "weekday": (dt // SECONDS_PER_DAY) % 7,
        "email_match": np.where(both, (p == r).astype(float), np.nan),
    }, index=df.index)


# ---------- entity keys ----------

def uid_start_day(df: pd.DataFrame) -> pd.Series:
    """Day the card holder was first seen: floor(day - D1). NaN when D1 is missing."""
    return np.floor(df["TransactionDT"] / SECONDS_PER_DAY - df["D1"])


def entity_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The raw key columns behind each entity and novelty pair."""
    return pd.DataFrame({
        "card1": df["card1"],
        "addr1": df["addr1"],
        "uid_start": uid_start_day(df),
        "P_emaildomain": df["P_emaildomain"].astype("object"),
    }, index=df.index)


def _codes(keys: pd.DataFrame) -> np.ndarray:
    """One integer per distinct key combination; -1 where any part is missing."""
    valid = keys.notna().all(axis=1).to_numpy()
    codes = np.full(len(keys), -1, dtype=np.int64)
    if valid.any():
        codes[valid] = keys[valid].groupby(list(keys.columns), sort=False).ngroup().to_numpy()
    return codes


def entity_codes(df: pd.DataFrame) -> dict[str, np.ndarray]:
    k = entity_frame(df)
    return {
        "card1": _codes(k[["card1"]]),
        "uid": _codes(k[["card1", "addr1", "uid_start"]]),
        "card1_email_new": _codes(k[["card1", "P_emaildomain"]]),
        "card1_addr_new": _codes(k[["card1", "addr1"]]),
    }


# ---------- history features (vectorised, past-only) ----------

def to_milli(amount) -> np.ndarray:
    """Amounts as whole thousandths of a dollar (int64), so sums are exact.

    Summing floats gives tiny rounding errors that depend on the order of the sum;
    integer sums do not. That keeps training and serving bit-for-bit identical.
    """
    return np.rint(np.asarray(amount, dtype=np.float64) * 1000).astype(np.int64)


def _past_only(t: np.ndarray, amt: np.ndarray, code: np.ndarray, prefix: str) -> dict[str, np.ndarray]:
    """Window counts, 30-day mean amount, amount ratio, seconds since previous.

    Sort rows by (entity, time). For row i, the rows of the same entity with an
    earlier time sit in a contiguous block just before it. searchsorted finds:
      hi   = first row with the same (entity, time) as i  -> rows before hi are strictly earlier
      lo_w = first row of the same entity with time >= t_i - window
    so rows lo_w .. hi-1 are exactly "same entity, within the window, strictly earlier".
    """
    n = len(t)
    order = np.lexsort((np.arange(n), t, code))
    c, ts, a = code[order], t[order], amt[order]
    key = c * _BIG + ts
    hi = np.searchsorted(key, key, side="left")
    group_start = np.searchsorted(key, c * _BIG - _BIG // 2, side="left")
    cum = np.concatenate([[0], np.cumsum(to_milli(a))])  # exact integer running total

    out: dict[str, np.ndarray] = {}
    for name, w in WINDOWS.items():
        lo = np.searchsorted(key, key - w, side="left")
        cnt = (hi - lo).astype(np.float64)
        out[f"{prefix}_cnt_{name}"] = cnt
        if name == MEAN_WINDOW:
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = (cum[hi] - cum[lo]) / 1000.0 / cnt  # 0/0 -> NaN when no history
            out[f"{prefix}_amt_mean_{name}"] = mean
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"{prefix}_amt_ratio_{name}"] = a / mean
    has_prev = hi > group_start
    prev_t = ts[np.maximum(hi - 1, 0)]
    out[f"{prefix}_secs_since_prev"] = np.where(has_prev, ts - prev_t, np.nan).astype(np.float64)

    unknown = c < 0  # missing entity: no history features
    result = {}
    for k, v in out.items():
        v = v.astype(np.float64)
        v[unknown] = np.nan
        back = np.empty(n, dtype=np.float64)
        back[order] = v
        result[k] = back
    return result


def _seen_before(t: np.ndarray, code: np.ndarray) -> np.ndarray:
    """1.0 if this key appeared at a strictly earlier time, else 0.0; NaN if key missing."""
    n = len(t)
    order = np.lexsort((np.arange(n), t, code))
    c, ts = code[order], t[order]
    key = c * _BIG + ts
    hi = np.searchsorted(key, key, side="left")
    group_start = np.searchsorted(key, c * _BIG - _BIG // 2, side="left")
    seen = (hi > group_start).astype(np.float64)
    seen[c < 0] = np.nan
    back = np.empty(n, dtype=np.float64)
    back[order] = seen
    return back


def history_features(df: pd.DataFrame) -> pd.DataFrame:
    t = df["TransactionDT"].to_numpy(dtype=np.int64)
    amt = df["TransactionAmt"].to_numpy(dtype=np.float64)
    codes = entity_codes(df)
    cols: dict[str, np.ndarray] = {}
    for e in ENTITIES:
        cols.update(_past_only(t, amt, codes[e], e))
    for name in NOVELTY_PAIRS:
        seen = _seen_before(t, codes[name])
        cols[name] = np.where(np.isnan(seen), np.nan, 1.0 - seen)  # "new" = not seen before
    return pd.DataFrame(cols, index=df.index)[history_feature_names()]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with every engineered feature added (df itself is not changed).

    Safe to run on the full dataset BEFORE splitting: each row only looks backwards
    in time and never at isFraud. tests/test_features.py checks both properties.
    """
    extra = pd.concat([basic_features(df), history_features(df)], axis=1)
    return pd.concat([df, extra], axis=1)


def model_feature_columns(df: pd.DataFrame) -> list[str]:
    """Every column the model may use: raw columns (minus id, time, label) + engineered.

    TransactionDT itself is left out on purpose: the model would learn "what period is
    it", which cannot carry over to future periods.
    """
    return [c for c in df.columns if c not in NOT_FEATURES]
