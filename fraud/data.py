"""Read the raw IEEE-CIS files once and save a compact parquet copy.

The Kaggle download is one zip (ieee-fraud-detection.zip). Put it in data/raw/.
You can also unzip it there; either works.

Only the *train* files have the label (isFraud), so the whole project uses them
and makes its own train / validation / test split by time.

Run:
    uv run python -m fraud.data
"""

from __future__ import annotations

import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from fraud.config import DATA_PROCESSED, DATA_RAW, SECONDS_PER_DAY, TRAIN_PARQUET

ZIP_NAME = "ieee-fraud-detection.zip"
EXPECTED_FILES = {
    "train_transaction.csv",
    "train_identity.csv",
    "test_transaction.csv",
    "test_identity.csv",
    "sample_submission.csv",
}

# Columns the host says are categorical and that hold text in the CSV.
# card1-card3, card5, addr1, addr2 are categorical too, but they are stored as
# numbers (codes); we keep them numeric here and decide per model later.
TEXT_CATEGORICAL = (
    ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"]
    + [f"M{i}" for i in range(1, 10)]
    + ["DeviceType", "DeviceInfo"]
)


@contextmanager
def _open_raw(name: str, raw_dir: Path):
    """Open one raw CSV, from the unzipped folder if present, else from the zip."""
    loose = raw_dir / name
    if loose.exists():
        with open(loose, "rb") as f:
            yield f
        return
    zip_path = raw_dir / ZIP_NAME
    if not zip_path.exists():
        raise FileNotFoundError(
            f"Neither {loose} nor {zip_path} exists. Download the competition data "
            "from Kaggle into data/raw/ first (see README)."
        )
    with zipfile.ZipFile(zip_path) as zf:
        unexpected = set(zf.namelist()) - EXPECTED_FILES
        if unexpected:
            raise ValueError(f"Unexpected files in {zip_path}: {sorted(unexpected)}")
        with zf.open(name) as f:
            yield f


def _shrink(df: pd.DataFrame) -> pd.DataFrame:
    """Use smaller dtypes so the 590k x 434 table fits comfortably in memory."""
    for col in df.columns:
        s = df[col]
        if col == "TransactionAmt":
            continue  # keep float64: the cents matter for some features
        if isinstance(s.dtype, pd.CategoricalDtype):
            continue
        if s.dtype == object or pd.api.types.is_string_dtype(s.dtype):
            # pandas 3 reads text as its own "str" dtype, older pandas as object
            df[col] = s.astype("category")
        elif s.dtype == np.float64:
            df[col] = s.astype(np.float32)
        elif s.dtype == np.int64:
            df[col] = pd.to_numeric(s, downcast="integer")
    return df


def read_raw(split: str = "train", raw_dir: Path = DATA_RAW) -> pd.DataFrame:
    """Return transactions joined with identity info, sorted by time.

    split: "train" (labelled) or "test" (Kaggle's unlabelled later period).
    """
    with _open_raw(f"{split}_transaction.csv", raw_dir) as f:
        trans = pd.read_csv(f)
    with _open_raw(f"{split}_identity.csv", raw_dir) as f:
        ident = pd.read_csv(f)
    # The test identity file spells columns "id-01"; train uses "id_01".
    ident.columns = [c.replace("-", "_") for c in ident.columns]
    ident["has_identity"] = np.int8(1)

    df = trans.merge(ident, on="TransactionID", how="left", validate="one_to_one")
    df["has_identity"] = df["has_identity"].fillna(0).astype(np.int8)
    df = df.sort_values(["TransactionDT", "TransactionID"], kind="stable")
    df = df.reset_index(drop=True)
    return _shrink(df)


def main() -> None:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df = read_raw("train")
    df.to_parquet(TRAIN_PARQUET, index=False)

    days = df["TransactionDT"] / SECONDS_PER_DAY
    n_fraud = int(df["isFraud"].sum())
    print(f"Saved {TRAIN_PARQUET}")
    print(f"  rows:          {len(df):,}")
    print(f"  columns:       {df.shape[1]}")
    print(f"  fraud rows:    {n_fraud:,} ({n_fraud / len(df):.3%})")
    print(f"  with identity: {df['has_identity'].mean():.1%}")
    print(f"  time span:     day {days.min():.1f} to day {days.max():.1f}")
    print(f"  memory:        {df.memory_usage(deep=True).sum() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
