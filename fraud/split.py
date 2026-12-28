"""Split transactions into train / validation / test BY TIME.

Why by time and not randomly: production always scores the future, and fraud clusters
per card, so a random split leaks both the future and known cards into training.

    train  = the past          -> the model learns from it
    valid  = the next month    -> we tune on it (early stopping, threshold, calibration)
    test   = the month after   -> used only for the final numbers, never for choices

Run:
    uv run python -m fraud.split
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from fraud.config import GAP_DAYS, SECONDS_PER_DAY, TEST_START_DAY, TRAIN_PARQUET, VALID_START_DAY


@dataclass(frozen=True)
class TimeSplit:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def time_split(
    df: pd.DataFrame,
    valid_start_day: float,
    test_start_day: float,
    gap_days: float = 0,
) -> TimeSplit:
    """Split df into three time periods using the TransactionDT column (seconds).

    A row's day is TransactionDT / SECONDS_PER_DAY (a float, e.g. 120.75).

        train: day <  valid_start_day - gap_days
        valid: valid_start_day <= day < test_start_day - gap_days
        test:  day >= test_start_day

    Rows inside a gap belong to no part. With gap_days=0 every row lands in
    exactly one part. A row exactly on a boundary goes to the LATER part.

    Rules:
      - Raise ValueError if gap_days < 0.
      - Raise ValueError if valid_start_day >= test_start_day - gap_days
        (the validation period would be empty or backwards).
      - Each part must be sorted by TransactionDT (oldest first), even if df is
        not, with a fresh 0..n-1 index (use .reset_index(drop=True)).
      - Do not change df itself.

    Checked by tests/test_split.py.
    """
    if gap_days < 0:
        raise ValueError(f"gap_days must be >= 0, got {gap_days}")
    if valid_start_day >= test_start_day - gap_days:
        raise ValueError(
            f"Validation period is empty: it starts on day {valid_start_day} but must "
            f"end before day {test_start_day - gap_days} (test start minus gap)."
        )

    # Sort once (stable, so equal times keep their order); then every part is sorted.
    ordered = df.sort_values("TransactionDT", kind="stable")
    day = ordered["TransactionDT"] / SECONDS_PER_DAY

    in_train = day < valid_start_day - gap_days
    in_valid = (day >= valid_start_day) & (day < test_start_day - gap_days)
    in_test = day >= test_start_day

    return TimeSplit(
        train=ordered[in_train].reset_index(drop=True),
        valid=ordered[in_valid].reset_index(drop=True),
        test=ordered[in_test].reset_index(drop=True),
    )


def describe_split(split: TimeSplit) -> pd.DataFrame:
    """One row per part: size, fraud count and rate, first and last day."""
    rows = []
    for name in ("train", "valid", "test"):
        part = getattr(split, name)
        day = part["TransactionDT"] / SECONDS_PER_DAY
        rows.append({
            "part": name,
            "rows": len(part),
            "share": len(part),
            "fraud": int(part["isFraud"].sum()),
            "fraud_rate": part["isFraud"].mean(),
            "first_day": day.min(),
            "last_day": day.max(),
        })
    out = pd.DataFrame(rows).set_index("part")
    out["share"] = out["share"] / out["share"].sum()
    return out


def load_split() -> TimeSplit:
    """The project's standard split of the processed training data."""
    df = pd.read_parquet(TRAIN_PARQUET)
    return time_split(df, VALID_START_DAY, TEST_START_DAY, GAP_DAYS)


def main() -> None:
    split = load_split()
    table = describe_split(split)
    print(table.to_string(formatters={
        "rows": "{:,}".format, "share": "{:.1%}".format, "fraud": "{:,}".format,
        "fraud_rate": "{:.2%}".format, "first_day": "{:.1f}".format,
        "last_day": "{:.1f}".format,
    }))


if __name__ == "__main__":
    main()
