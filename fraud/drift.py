"""Drift check: are this week's inputs distributed like the training data?

Population Stability Index (PSI) per feature:
  1. cut the training values into bins (10 equal-count bins for numbers; the top
     categories + "other" for text; missing values always get their own bin)
  2. p_ref = share of training rows per bin, p_now = share of this week's rows per bin
  3. PSI = sum over bins of (p_now - p_ref) * ln(p_now / p_ref)

Common rule of thumb: < 0.1 stable, 0.1-0.25 worth a look, > 0.25 significant shift.
Drift does not prove the model got worse (labels arrive weeks later), but it is the
earliest warning available.

Run (after fraud.train):
    uv run python -m fraud.drift
Writes models/drift_reference.json (used by the API's /drift) and reports/drift.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from fraud import plotting
from fraud.config import (
    FIGURES, GAP_DAYS, MODELS, REPORTS, SECONDS_PER_DAY, TEST_START_DAY, TRAIN_PARQUET,
    VALID_START_DAY,
)
from fraud.features import add_features
from fraud.split import time_split

N_MONITORED = 20
N_BINS = 10
TOP_CATEGORIES = 10
_EPS = 1e-4
MISSING = "__missing__"
OTHER = "__other__"


def build_reference(values: pd.Series) -> dict:
    if isinstance(values.dtype, pd.CategoricalDtype) or values.dtype == object:
        s = values.astype("object")
        top = s.value_counts().head(TOP_CATEGORIES).index.astype(str).tolist()
        ref = {"kind": "categorical", "categories": top}
    else:
        v = values.astype(np.float64)
        edges = np.unique(np.nanquantile(v, np.linspace(0, 1, N_BINS + 1)[1:-1])).tolist()
        ref = {"kind": "numeric", "edges": edges}
    ref["proportions"] = bin_shares(values, ref).tolist()
    return ref


def bin_shares(values: pd.Series, ref: dict) -> np.ndarray:
    """Share of values in each reference bin; the last bin is 'missing'."""
    if ref["kind"] == "categorical":
        s = values.astype("object")
        labels = np.where(s.isna(), MISSING,
                          np.where(s.astype(str).isin(ref["categories"]), s.astype(str), OTHER))
        bins = ref["categories"] + [OTHER, MISSING]
        counts = pd.Series(labels).value_counts().reindex(bins, fill_value=0).to_numpy()
    else:
        v = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
        missing = np.isnan(v)
        idx = np.searchsorted(ref["edges"], v[~missing], side="right")
        counts = np.r_[np.bincount(idx, minlength=len(ref["edges"]) + 1), missing.sum()]
    return counts / max(counts.sum(), 1)


def psi(p_ref: np.ndarray, p_now: np.ndarray) -> float:
    p_ref = np.clip(np.asarray(p_ref, dtype=float), _EPS, None)
    p_now = np.clip(np.asarray(p_now, dtype=float), _EPS, None)
    return float(np.sum((p_now - p_ref) * np.log(p_now / p_ref)))


def status(value: float) -> str:
    return "stable" if value < 0.1 else ("watch" if value < 0.25 else "shifted")


def compare(reference: dict, current: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature, ref in reference["features"].items():
        if feature not in current:
            continue
        value = psi(ref["proportions"], bin_shares(current[feature], ref))
        rows.append({"feature": feature, "psi": value, "status": status(value)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def plot_psi(tables: dict[str, pd.DataFrame], path) -> None:
    fig, axes = plotting.plt.subplots(1, len(tables), figsize=(6 * len(tables), 6), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, (title, t) in zip(axes, tables.items()):
        t = t.iloc[::-1]
        colours = [plotting.FRAUD if v >= 0.25 else plotting.LEGIT for v in t["psi"]]
        ax.barh(t["feature"], t["psi"], color=colours, height=0.6)
        ax.axvline(0.1, color=plotting.INK_2, linestyle="--", linewidth=1)
        ax.axvline(0.25, color=plotting.INK_2, linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("PSI vs training  (dashed: 0.1 watch, 0.25 shifted; orange = shifted)")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    plotting.save(fig, path)


def main() -> None:
    plotting.setup()
    meta = json.loads((MODELS / "meta.json").read_text())
    monitored = list(dict.fromkeys(meta["top_gain_features"][:N_MONITORED] + ["amt_log", "ProductCD"]))

    df = add_features(pd.read_parquet(TRAIN_PARQUET))
    split = time_split(df, VALID_START_DAY, TEST_START_DAY, GAP_DAYS)
    reference = {"source": "training period (days 1-120)", "n_rows": len(split.train),
                 "features": {f: build_reference(split.train[f]) for f in monitored}}
    (MODELS / "drift_reference.json").write_text(json.dumps(reference, indent=1))

    day = split.test["TransactionDT"] / SECONDS_PER_DAY
    last_day = np.floor(day.max())
    weeks = {
        f"first test week (days {TEST_START_DAY}-{TEST_START_DAY + 6})":
            split.test[day < TEST_START_DAY + 7],
        f"last test week (days {last_day - 6:.0f}-{last_day:.0f})":
            split.test[day >= last_day - 6],
    }
    tables = {name: compare(reference, week) for name, week in weeks.items()}
    out = {name: {"rows": len(weeks[name]), "features": t.round(4).to_dict("records")}
           for name, t in tables.items()}
    (REPORTS / "drift.json").write_text(json.dumps(out, indent=2))
    plot_psi(tables, FIGURES / "drift_psi.png")

    for name, t in tables.items():
        print(f"\n{name}: {len(weeks[name]):,} transactions")
        print(t.head(10).round(3).to_string(index=False))
        print("status counts:", t["status"].value_counts().to_dict())


if __name__ == "__main__":
    main()
