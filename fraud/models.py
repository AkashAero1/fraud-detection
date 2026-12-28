"""The two model families and the three ways of handling class imbalance.

Logistic regression (baseline): one weight per input, so it can only add up evidence
in straight lines. Needs numbers without gaps, so we fill missing values, squash huge
counts with a log, and one-hot encode categories.

LightGBM (main model): gradient-boosted decision trees. Handles missing values and
categories itself, and learns interactions ("mobile AND new email AND product C").

Imbalance options (training data only, never validation or test):
    none        - train on the data as it is
    weights     - every fraud row counts (legit / fraud) times more in the loss
    smote       - (logistic regression) add synthetic fraud rows until fraud = 1/5 of legit
    undersample - (LightGBM) keep all fraud, keep a random 5 legit rows per fraud row
"""

from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from fraud.config import SEED
from fraud.features import ENGINEERED

RESAMPLE_RATIO = 5  # legit rows per fraud row after SMOTE / undersampling

# ---------- logistic regression ----------

LR_NUMERIC = (
    [f"C{i}" for i in range(1, 15)]
    + [f"D{i}" for i in range(1, 16)]
    + ["dist1", "dist2", "has_identity"]
    + [f"id_{i:02d}" for i in range(1, 12)]
    + ENGINEERED
)
LR_CATEGORICAL = (
    ["ProductCD", "card4", "card6", "DeviceType", "P_emaildomain", "R_emaildomain"]
    + [f"M{i}" for i in range(1, 10)]
)


def signed_log1p(x):
    """log(1 + |x|) with the sign kept: tames counts in the thousands, keeps negatives."""
    return np.sign(x) * np.log1p(np.abs(x))


def as_text(x: pd.DataFrame) -> pd.DataFrame:
    """Categories as plain strings, with 'missing' as its own category."""
    x = x.astype("object")
    return x.where(x.notna(), "missing").astype(str)


def lr_pipeline(imbalance: str) -> Pipeline:
    numeric = make_pipeline(
        FunctionTransformer(signed_log1p, feature_names_out="one-to-one"),
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
    )
    categorical = make_pipeline(
        FunctionTransformer(as_text, feature_names_out="one-to-one"),
        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100,
                      sparse_output=False),
    )
    pre = ColumnTransformer([("num", numeric, LR_NUMERIC), ("cat", categorical, LR_CATEGORICAL)])
    steps = [("prep", pre)]
    if imbalance == "smote":
        steps.append(("smote", SMOTE(sampling_strategy=1 / RESAMPLE_RATIO, random_state=SEED)))
    weight = "balanced" if imbalance == "weights" else None
    # alpha = regularisation strength (sklearn >= 1.10 name for 1/C); 1.0 is the usual default
    steps.append(("lr", LogisticRegression(alpha=1.0, class_weight=weight, max_iter=1000)))
    return Pipeline(steps)


def fit_lr(train: pd.DataFrame, imbalance: str) -> tuple[Pipeline, dict]:
    if imbalance not in {"none", "weights", "smote"}:
        raise ValueError(imbalance)
    t0 = time.time()
    model = lr_pipeline(imbalance).fit(train[LR_NUMERIC + LR_CATEGORICAL], train["isFraud"])
    return model, {"fit_seconds": round(time.time() - t0, 1)}


def predict_lr(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(df[LR_NUMERIC + LR_CATEGORICAL])[:, 1]


# ---------- LightGBM ----------

LGBM_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.1,
    "num_leaves": 127,
    "min_child_samples": 100,
    "feature_fraction": 0.5,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "cat_smooth": 20,
    "metric": "average_precision",
    "verbosity": -1,
    "seed": SEED,
    "deterministic": True,
    "force_col_wise": True,
}
MAX_ROUNDS = 4_000
EARLY_STOPPING = 100  # stop after 100 rounds without a better validation PR-AUC


def undersample(train: pd.DataFrame, ratio: int = RESAMPLE_RATIO, seed: int = SEED) -> pd.DataFrame:
    fraud = train[train["isFraud"] == 1]
    legit = train[train["isFraud"] == 0]
    keep = legit.sample(n=min(len(legit), ratio * len(fraud)), random_state=seed)
    return pd.concat([fraud, keep]).sort_values("TransactionDT", kind="stable")


def fit_lgbm(train: pd.DataFrame, valid: pd.DataFrame, features: list[str],
             imbalance: str) -> tuple[lgb.Booster, dict]:
    """Train with early stopping on validation PR-AUC (average precision)."""
    if imbalance not in {"none", "weights", "undersample"}:
        raise ValueError(imbalance)
    params = dict(LGBM_PARAMS)
    if imbalance == "undersample":
        train = undersample(train)
    if imbalance == "weights":
        params["scale_pos_weight"] = float((train["isFraud"] == 0).sum() / train["isFraud"].sum())

    t0 = time.time()
    dtrain = lgb.Dataset(train[features], train["isFraud"], free_raw_data=False)
    dvalid = lgb.Dataset(valid[features], valid["isFraud"], reference=dtrain)
    booster = lgb.train(
        params, dtrain, num_boost_round=MAX_ROUNDS, valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
    )
    info = {
        "fit_seconds": round(time.time() - t0, 1),
        "best_iteration": int(booster.best_iteration),
        "train_rows": int(len(train)),
        "scale_pos_weight": params.get("scale_pos_weight"),
    }
    return booster, info


def predict_lgbm(booster: lgb.Booster, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    return booster.predict(df[features], num_iteration=booster.best_iteration)
