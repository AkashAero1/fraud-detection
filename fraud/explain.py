"""SHAP explanations: which features drive the model overall, and for one transaction.

SHAP gives every feature a signed contribution for one prediction. The contributions
add up exactly to the model's raw score (log-odds): baseline + sum(contributions).
Positive = pushes towards fraud, negative = towards legit.
  global view : average |contribution| over many transactions -> overall importance
  local view  : the contributions for one transaction -> "why this one was flagged"

For LightGBM, shap.TreeExplainer uses the exact TreeSHAP algorithm (built into
LightGBM itself); the API uses the same numbers via booster.predict(pred_contrib=True).

Run (after fraud.train):
    uv run python -m fraud.explain
"""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

from fraud import plotting
from fraud.config import FIGURES, GAP_DAYS, MODELS, REPORTS, SEED, TEST_START_DAY, TRAIN_PARQUET, VALID_START_DAY
from fraud.features import add_features
from fraud.reasons import describe
from fraud.split import time_split

N_SAMPLE = 5_000
N_TOP = 20
BLUE_RAMP = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]


def shap_values(booster: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    sv = shap.TreeExplainer(booster).shap_values(X)
    if isinstance(sv, list):  # older shap returns [legit, fraud] for binary models
        sv = sv[1]
    return np.asarray(sv)


def plot_global(names, mean_abs, path):
    fig, ax = plotting.plt.subplots(figsize=(8, 7))
    ax.barh(names[::-1], mean_abs[::-1], color=plotting.LEGIT, height=0.6)
    ax.set_title(f"Top {len(names)} features by mean |SHAP| (test month sample)")
    ax.set_xlabel("Average absolute contribution to the fraud score (log-odds)")
    ax.grid(axis="y", visible=False)
    plotting.save(fig, path)


def plot_beeswarm(X: pd.DataFrame, sv: np.ndarray, names: list[str], cols: list[int], path):
    """Each dot = one transaction. x = contribution; colour = the feature's value (light = low)."""
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    rng = np.random.default_rng(SEED)
    fig, ax = plotting.plt.subplots(figsize=(9, 7))
    for row, (name, j) in enumerate(zip(names[::-1], cols[::-1])):
        x = sv[:, j]
        v = X.iloc[:, j]
        y = row + rng.uniform(-0.3, 0.3, len(x))
        if isinstance(v.dtype, pd.CategoricalDtype):
            ax.scatter(x, y, s=4, color=plotting.AXIS, alpha=0.6, linewidths=0)
        else:
            rank = v.rank(pct=True).to_numpy()
            nan = np.isnan(rank)
            ax.scatter(x[nan], y[nan], s=4, color=plotting.AXIS, alpha=0.6, linewidths=0)
            ax.scatter(x[~nan], y[~nan], s=4, c=rank[~nan], cmap=cmap, vmin=0, vmax=1,
                       alpha=0.8, linewidths=0)
    ax.set_yticks(range(len(names)), names[::-1])
    ax.axvline(0, color=plotting.INK_2, linewidth=1)
    ax.set_xlabel("Contribution to fraud score (log-odds)   ← legit | fraud →")
    ax.set_title("How feature values push the score\n"
                 "(dot colour = feature value: light low, dark high; grey = missing or category)")
    ax.grid(axis="y", visible=False)
    plotting.save(fig, path)


def plot_local(contrib: pd.Series, title: str, path, k: int = 10):
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(k)[::-1]
    colours = [plotting.FRAUD if v > 0 else plotting.LEGIT for v in top]
    fig, ax = plotting.plt.subplots(figsize=(8, 4.8))
    ax.barh(top.index, top.values, color=colours, height=0.6)
    ax.axvline(0, color=plotting.INK_2, linewidth=1)
    ax.set_xlabel("Contribution to fraud score (log-odds)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=plotting.FRAUD, label="pushes towards fraud"),
                       Patch(color=plotting.LEGIT, label="pushes towards legit")],
              loc="lower right")
    plotting.save(fig, path)


def main() -> None:
    plotting.setup()
    meta = json.loads((MODELS / "meta.json").read_text())
    feats = meta["features"]
    booster = lgb.Booster(model_file=str(MODELS / "lgbm.txt"))

    df = add_features(pd.read_parquet(TRAIN_PARQUET))
    te = time_split(df, VALID_START_DAY, TEST_START_DAY, GAP_DAYS).test
    preds = pd.read_parquet(MODELS / "test_predictions.parquet")
    te = te.merge(preds, on="TransactionID", how="left", validate="one_to_one")

    sample = te.sample(N_SAMPLE, random_state=SEED)
    X = sample[feats]
    sv = shap_values(booster, X)
    native = booster.predict(X.head(200), pred_contrib=True)[:, :-1]
    max_diff = float(np.abs(native - sv[:200]).max())

    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(-mean_abs)[:N_TOP]
    names = [feats[j] for j in order]
    plot_global(names, mean_abs[order], FIGURES / "shap_global.png")
    plot_beeswarm(X, sv, names[:12], list(order[:12]), FIGURES / "shap_beeswarm.png")

    # Local examples: the most confident caught fraud and the most confident false alarm.
    examples = {}
    for key, mask, label in [
        ("caught_fraud", te["isFraud"] == 1, "fraud"),
        ("false_alarm", te["isFraud"] == 0, "legit"),
    ]:
        row = te[mask].sort_values("p_calibrated").iloc[[-1]]
        contrib = pd.Series(booster.predict(row[feats], pred_contrib=True)[0][:-1], index=feats)
        p = float(row["p_calibrated"].iloc[0])
        plot_local(contrib, f"One test transaction: fraud probability {p:.2f}, actually {label}",
                   FIGURES / f"shap_example_{key}.png")
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(5)
        examples[key] = {"probability": p, "actual": label,
                         "top_contributions": [{"feature": f, "description": describe(f),
                                                "shap_log_odds": round(float(v), 4)}
                                               for f, v in top.items()]}

    out = {
        "sample_rows": N_SAMPLE,
        "shap_vs_lightgbm_native_max_abs_diff": max_diff,
        "global_top": [{"feature": feats[j], "description": describe(feats[j]),
                        "mean_abs_shap": round(float(mean_abs[j]), 4)} for j in order],
        "examples": examples,
    }
    (REPORTS / "explain.json").write_text(json.dumps(out, indent=2))
    print(f"SHAP library vs LightGBM native contributions, max difference: {max_diff:.2e}")
    print("Top features by mean |SHAP|:")
    for r in out["global_top"][:15]:
        print(f"  {r['feature']:22s} {r['mean_abs_shap']:.4f}  {r['description']}")


if __name__ == "__main__":
    main()
