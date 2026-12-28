"""Explore the data: how rare fraud is, how it moves over time, what differs.

Writes figures to reports/figures/ and numbers to reports/eda_summary.json.

Run (after fraud.data):
    uv run python -m fraud.eda

Note on peeking: the "which features differ" part looks only at the earliest
60% of transactions (by time). The later part will become our validation and
test periods, and choosing features by looking at test data is a quiet form of
leakage. The timeline charts use everything because we need the whole timeline
to choose where to split.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from fraud import plotting
from fraud.config import FIGURES, REPORTS, SECONDS_PER_DAY, TRAIN_PARQUET

EXPLORE_FRACTION = 0.60
NOT_FEATURES = {"TransactionID", "isFraud", "TransactionDT"}


def overview(df: pd.DataFrame) -> dict:
    y = df["isFraud"]
    days = df["TransactionDT"] / SECONDS_PER_DAY
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "fraud_rows": int(y.sum()),
        "fraud_rate": float(y.mean()),
        "legit_per_fraud": float((1 - y.mean()) / y.mean()),
        "first_day": float(days.min()),
        "last_day": float(days.max()),
        "share_with_identity": float(df["has_identity"].mean()),
        "fraud_rate_with_identity": float(y[df["has_identity"] == 1].mean()),
        "fraud_rate_without_identity": float(y[df["has_identity"] == 0].mean()),
        "accuracy_of_always_saying_legit": float(1 - y.mean()),
    }


def weekly(df: pd.DataFrame) -> pd.DataFrame:
    week = (df["TransactionDT"] // (7 * SECONDS_PER_DAY)).astype(int)
    g = df.groupby(week)["isFraud"].agg(transactions="size", fraud="sum")
    g["fraud_rate"] = g["fraud"] / g["transactions"]
    g.index.name = "week"
    return g


def plot_weekly(w: pd.DataFrame) -> None:
    # Two panels with their own y-axes, never one chart with two y-scales.
    fig, (a1, a2) = plotting.plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    a1.plot(w.index, w["transactions"] / 1000, color=plotting.LEGIT)
    a1.set_title("Transactions per week (thousands)")
    a1.set_ylim(bottom=0)
    a2.plot(w.index, w["fraud_rate"] * 100, color=plotting.FRAUD)
    a2.set_title("Fraud rate per week (%)")
    a2.set_ylim(bottom=0)
    a2.set_xlabel("Week since the data's reference time")
    # The first and last weeks are partial; mark that so nobody over-reads them.
    a2.annotate("partial weeks at both ends", xy=(0.99, 0.04), xycoords="axes fraction",
                ha="right", fontsize=8, color=plotting.INK_2)
    fig.tight_layout()
    plotting.save(fig, FIGURES / "eda_weekly.png")


def rate_by(df: pd.DataFrame, col: str, top: int = 10, min_count: int = 500) -> pd.DataFrame:
    s = df[col].astype("object").fillna("(missing)")
    g = df.groupby(s, observed=True)["isFraud"].agg(transactions="size", fraud_rate="mean")
    g = g[g["transactions"] >= min_count].sort_values("transactions", ascending=False).head(top)
    return g.sort_values("fraud_rate")


def plot_categories(tables: dict[str, pd.DataFrame], overall: float) -> None:
    fig, axes = plotting.plt.subplots(2, 2, figsize=(10, 7))
    for ax, (col, t) in zip(axes.flat, tables.items()):
        labels = [str(i) for i in t.index]
        ax.barh(labels, t["fraud_rate"] * 100, color=plotting.FRAUD, height=0.6)
        ax.axvline(overall * 100, color=plotting.INK_2, linewidth=1, linestyle="--")
        ax.set_title(col)
        ax.set_xlabel("Fraud rate (%)   dashed line = overall")
        for i, (rate, n) in enumerate(zip(t["fraud_rate"], t["transactions"])):
            ax.text(rate * 100, i, f" {rate:.1%}  (n={n:,})", va="center",
                    fontsize=8, color=plotting.INK,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        ax.set_xlim(0, max(t["fraud_rate"].max() * 100 * 1.6, overall * 100 * 2))
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    plotting.save(fig, FIGURES / "eda_fraud_rate_by_category.png")


def plot_amounts(df: pd.DataFrame) -> dict:
    logamt = np.log10(df["TransactionAmt"].clip(lower=0.01))
    bins = np.linspace(logamt.min(), logamt.max(), 60)
    fig, ax = plotting.plt.subplots(figsize=(9, 4))
    for label, mask, colour in [("Legit", df["isFraud"] == 0, plotting.LEGIT),
                                ("Fraud", df["isFraud"] == 1, plotting.FRAUD)]:
        ax.hist(logamt[mask], bins=bins, density=True, histtype="step",
                linewidth=2, color=colour, label=label)
    ticks = [1, 10, 100, 1000, 10000]
    ax.set_xticks(np.log10(ticks), [f"${t:,}" for t in ticks])
    ax.set_title("Transaction amount, fraud vs legit (each curve sums to 1)")
    ax.set_xlabel("Amount (USD, log scale)")
    ax.set_ylabel("Share of transactions")
    ax.legend()
    plotting.save(fig, FIGURES / "eda_amounts.png")
    amt = df.groupby("isFraud")["TransactionAmt"]
    return {"median_amount_legit": float(amt.median()[0]),
            "median_amount_fraud": float(amt.median()[1]),
            "mean_amount_legit": float(amt.mean()[0]),
            "mean_amount_fraud": float(amt.mean()[1])}


def plot_hours(df: pd.DataFrame) -> pd.Series:
    hour = (df["TransactionDT"] // 3600) % 24
    rate = df.groupby(hour)["isFraud"].mean()
    fig, ax = plotting.plt.subplots(figsize=(9, 3.6))
    ax.bar(rate.index, rate.values * 100, color=plotting.FRAUD, width=0.7)
    ax.set_title("Fraud rate by hour of day (hour counted from the reference time)")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Fraud rate (%)")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(axis="x", visible=False)
    plotting.save(fig, FIGURES / "eda_hour_of_day.png")
    return rate


def separation(df: pd.DataFrame) -> pd.DataFrame:
    """How well does each numeric column alone separate fraud from legit?

    Uses the ROC-AUC of the raw column, with missing values treated as their own
    (lowest) value, so "this column is missing" also counts as a signal.
    separation = |AUC - 0.5| * 2: 0 means no signal, 1 means a perfect split.
    (ROC-AUC is fine for *ranking columns* here; for judging models we will use
    PR-AUC, because fraud is rare: see the README.)
    """
    y = df["isFraud"].to_numpy()
    rows = []
    for col in df.columns:
        if col in NOT_FEATURES or isinstance(df[col].dtype, pd.CategoricalDtype):
            continue
        x = df[col].to_numpy(dtype=np.float64)
        missing = np.isnan(x)
        if missing.all() or np.nanstd(x) == 0:
            continue
        filled = np.where(missing, np.nanmin(x) - 1, x)
        auc = roc_auc_score(y, filled)
        rows.append({
            "column": col,
            "auc": auc,
            "separation": abs(auc - 0.5) * 2,
            "higher_means": "fraud" if auc > 0.5 else "legit",
            "missing_in_legit": float(missing[y == 0].mean()),
            "missing_in_fraud": float(missing[y == 1].mean()),
        })
    return pd.DataFrame(rows).sort_values("separation", ascending=False).reset_index(drop=True)


def plot_separation(sep: pd.DataFrame, top: int = 20) -> None:
    t = sep.head(top).iloc[::-1]
    fig, ax = plotting.plt.subplots(figsize=(8, 6.5))
    ax.barh(t["column"], t["separation"], color=plotting.LEGIT, height=0.6)
    ax.set_title(f"Top {top} single columns by how well they separate fraud\n"
                 f"(earliest {EXPLORE_FRACTION:.0%} of transactions only)")
    ax.set_xlabel("Separation = |ROC-AUC - 0.5| x 2   (0 = none, 1 = perfect)")
    ax.grid(axis="y", visible=False)
    plotting.save(fig, FIGURES / "eda_top_columns.png")


def card_repeats(df: pd.DataFrame) -> dict:
    per_card = df.groupby("card1").size()
    return {
        "distinct_card1": int(per_card.size),
        "median_tx_per_card1": float(per_card.median()),
        "share_tx_whose_card1_seen_10plus_times": float(
            df["card1"].map(per_card).ge(10).mean()),
    }


def main() -> None:
    plotting.setup()
    df = pd.read_parquet(TRAIN_PARQUET)
    summary = {"overview": overview(df)}

    w = weekly(df)
    plot_weekly(w)
    summary["weekly"] = {
        "weeks": int(len(w)),
        "fraud_rate_min": float(w["fraud_rate"].iloc[1:-1].min()),
        "fraud_rate_max": float(w["fraud_rate"].iloc[1:-1].max()),
    }

    overall = summary["overview"]["fraud_rate"]
    tables = {c: rate_by(df, c) for c in ["ProductCD", "card4", "card6", "DeviceType"]}
    plot_categories(tables, overall)
    summary["by_category"] = {c: t.round(4).reset_index().astype({c: str}).to_dict("records")
                              for c, t in tables.items()}
    email = rate_by(df, "P_emaildomain", top=12)
    summary["by_category"]["P_emaildomain"] = (
        email.round(4).reset_index().astype({"P_emaildomain": str}).to_dict("records"))

    summary["amounts"] = plot_amounts(df)
    hours = plot_hours(df)
    summary["hour_of_day"] = {"lowest_rate_hour": int(hours.idxmin()),
                              "lowest_rate": float(hours.min()),
                              "highest_rate_hour": int(hours.idxmax()),
                              "highest_rate": float(hours.max())}
    summary["card1_repeats"] = card_repeats(df)

    early = df.iloc[: int(len(df) * EXPLORE_FRACTION)]
    sep = separation(early)
    plot_separation(sep)
    summary["top_columns_early_period"] = sep.head(20).round(4).to_dict("records")
    summary["explore_fraction"] = EXPLORE_FRACTION
    summary["explore_until_day"] = float(early["TransactionDT"].max() / SECONDS_PER_DAY)

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "eda_summary.json").write_text(json.dumps(summary, indent=2))

    o = summary["overview"]
    print(f"Rows {o['rows']:,}; fraud {o['fraud_rows']:,} ({o['fraud_rate']:.2%}); "
          f"{o['legit_per_fraud']:.0f} legit per fraud")
    print(f"Always saying 'legit' would be {o['accuracy_of_always_saying_legit']:.2%} accurate "
          f"and catch zero fraud.")
    print(f"Weekly fraud rate (full weeks) ranges {summary['weekly']['fraud_rate_min']:.2%} "
          f"to {summary['weekly']['fraud_rate_max']:.2%}")
    print(f"Fraud rate with identity info {o['fraud_rate_with_identity']:.2%}, "
          f"without {o['fraud_rate_without_identity']:.2%}")
    a = summary["amounts"]
    print(f"Median amount: legit ${a['median_amount_legit']:.2f}, "
          f"fraud ${a['median_amount_fraud']:.2f}")
    print("Top separating columns (early period):")
    print(sep.head(10)[["column", "auc", "separation", "missing_in_legit",
                        "missing_in_fraud"]].round(3).to_string(index=False))
    print(f"Figures in {FIGURES}")


if __name__ == "__main__":
    main()
