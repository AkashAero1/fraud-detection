"""Paths and constants shared by every step."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

TRAIN_PARQUET = DATA_PROCESSED / "train.parquet"

SEED = 42
SECONDS_PER_DAY = 86_400

# Time split (days counted from the data's reference time; the data covers days 1-182).
# train: days 1-120 (about 4 months)   valid: days 121-150   test: days 151-182
VALID_START_DAY = 121
TEST_START_DAY = 151
GAP_DAYS = 0

# Cost model (ASSUMPTIONS, not facts from the data; change them and rerun):
# the data's amounts are in USD; we convert at a fixed rate to talk in rupees.
USD_TO_INR = 88.0
# A false alarm costs reviewer time plus an annoyed (maybe lost) customer.
FALSE_ALARM_COST_INR = 500.0
# Missed fraud costs the full transaction amount (the merchant eats the chargeback).

# Reporting
TARGET_PRECISION = 0.80   # "recall at 80% precision": 4 in 5 alerts are real fraud
N_BOOT = 1_000            # bootstrap resamples for confidence intervals
