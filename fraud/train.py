"""Train, compare, calibrate, choose a decision rule, then evaluate on test.

Order matters (it is the leakage story):
  1. every experiment is judged on VALIDATION only
  2. the winner is calibrated on validation
  3. the decision rule (threshold / cost rule) is chosen on validation
  4. only then: one evaluation on TEST, with bootstrap confidence intervals

Run:
    uv run python -m fraud.train
Writes models/ (model + everything the API needs), reports/results.json, figures.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from fraud import plotting
from fraud.calibration import PlattCalibrator, brier, ece, reliability_table
from fraud.config import (
    FALSE_ALARM_COST_INR, FIGURES, GAP_DAYS, MODELS, N_BOOT, REPORTS, SEED,
    TARGET_PRECISION, TEST_START_DAY, TRAIN_PARQUET, USD_TO_INR, VALID_START_DAY,
)
from fraud.features import ENGINEERED, add_features, model_feature_columns
from fraud.metrics import (
    best_threshold, bootstrap, confusion, cost_curve, expected_cost_flags, interval,
    pr_auc, recall_at_precision, roc_auc, total_cost,
)
from fraud.models import fit_lgbm, fit_lr, predict_lgbm, predict_lr
from fraud.split import describe_split, time_split
from sklearn.metrics import precision_recall_curve

EXPERIMENTS = [
    # name,                          family, features,     imbalance
    ("LR",                           "lr",   "engineered", "none"),
    ("LR + class weights",           "lr",   "engineered", "weights"),
    ("LR + SMOTE",                   "lr",   "engineered", "smote"),
    ("LightGBM, raw columns only",   "lgbm", "raw",        "none"),
    ("LightGBM",                     "lgbm", "engineered", "none"),
    ("LightGBM + class weights",     "lgbm", "engineered", "weights"),
    ("LightGBM + undersampling",     "lgbm", "engineered", "undersample"),
]


def ranking_metrics(y, p) -> dict:
    rec, _ = recall_at_precision(y, p, TARGET_PRECISION)
    return {"pr_auc": pr_auc(y, p), "roc_auc": roc_auc(y, p), "recall_at_precision": rec}


def ranking_stat(y, p):
    return np.array([pr_auc(y, p), roc_auc(y, p), recall_at_precision(y, p, TARGET_PRECISION)[0]])


def run_experiments(tr, va, all_feats, raw_feats):
    y_va = va["isFraud"].to_numpy()
    rows, fitted = [], {}
    for name, family, feats_kind, imbalance in EXPERIMENTS:
        print(f"  training {name} ...", flush=True)
        if family == "lr":
            model, info = fit_lr(tr, imbalance)
            p_va = predict_lr(model, va)
            feats = None
        else:
            feats = all_feats if feats_kind == "engineered" else raw_feats
            model, info = fit_lgbm(tr, va, feats, imbalance)
            p_va = predict_lgbm(model, va, feats)
        m = ranking_metrics(y_va, p_va)
        rows.append({"name": name, "family": family, "features": feats_kind,
                     "imbalance": imbalance, **{f"valid_{k}": v for k, v in m.items()}, **info})
        fitted[name] = (model, feats)
        print(f"    valid PR-AUC {m['pr_auc']:.4f}  ROC-AUC {m['roc_auc']:.4f}  "
              f"recall@{TARGET_PRECISION:.0%}P {m['recall_at_precision']:.4f}  ({info['fit_seconds']}s)",
              flush=True)
    return pd.DataFrame(rows), fitted


def policies(p, amount_inr, thr_cost, thr_prec):
    return {
        "approve everything": np.zeros(len(p), dtype=bool),
        "threshold 0.5": p >= 0.5,
        f"threshold for {TARGET_PRECISION:.0%} precision": p >= thr_prec,
        "cost-optimal threshold": p >= thr_cost,
        "expected-cost rule": expected_cost_flags(p, amount_inr, FALSE_ALARM_COST_INR),
    }


def policy_table(y, p, amount_inr, thr_cost, thr_prec) -> pd.DataFrame:
    rows = []
    total_fraud_inr = amount_inr[y == 1].sum()
    for name, flag in policies(p, amount_inr, thr_cost, thr_prec).items():
        c = confusion(y, flag)
        cost = total_cost(y, flag, amount_inr, FALSE_ALARM_COST_INR)
        rows.append({
            "policy": name, "cost_inr": cost, **c,
            "flagged": c["tp"] + c["fp"],
            "fraud_caught_share": c["tp"] / max(c["tp"] + c["fn"], 1),
            "fraud_inr_caught_share": amount_inr[(y == 1) & flag].sum() / total_fraud_inr,
            "precision": c["tp"] / max(c["tp"] + c["fp"], 1),
        })
    return pd.DataFrame(rows)


def plot_pr_curves(y, curves: dict, path):
    fig, ax = plotting.plt.subplots(figsize=(7, 5))
    colours = [plotting.LEGIT, plotting.FRAUD]
    for (label, p), colour in zip(curves.items(), colours):
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, color=colour, label=f"{label} (PR-AUC {pr_auc(y, p):.3f})")
    ax.axhline(y.mean(), color=plotting.INK_2, linestyle="--", linewidth=1)
    ax.annotate(f"random guessing = fraud rate ({y.mean():.1%})", xy=(0.01, y.mean() + 0.015),
                xycoords=("axes fraction", "data"), ha="left", fontsize=8, color=plotting.INK_2)
    ax.axhline(TARGET_PRECISION, color=plotting.AXIS, linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall (share of fraud caught)")
    ax.set_ylabel("Precision (share of alerts that are fraud)")
    ax.set_title("Precision-recall on the test month")
    ax.legend(loc="upper right")
    plotting.save(fig, path)


def plot_cost_curve(y, p, amount_inr, thr_cost, path):
    thresholds, costs = cost_curve(y, p, amount_inr, FALSE_ALARM_COST_INR)
    finite = np.isfinite(thresholds)
    fig, ax = plotting.plt.subplots(figsize=(8, 4))
    ax.plot(thresholds[finite], costs[finite] / 1e5, color=plotting.LEGIT)
    best = costs[thresholds == thr_cost][0]
    ax.scatter([thr_cost], [best / 1e5], color=plotting.FRAUD, zorder=3, s=40)
    ax.annotate(f"  lowest cost at threshold {thr_cost:.3f}", xy=(thr_cost, best / 1e5),
                fontsize=9, color=plotting.INK, va="bottom")
    ax.axhline(costs[0] / 1e5, color=plotting.INK_2, linestyle="--", linewidth=1)
    ax.annotate("approve everything", xy=(0.99, costs[0] / 1e5), xycoords=("axes fraction", "data"),
                ha="right", va="bottom", fontsize=8, color=plotting.INK_2)
    ax.set_xscale("log")
    ax.set_xlabel("Threshold on calibrated fraud probability (log scale)")
    ax.set_ylabel("Total cost (₹ lakh)")
    ax.set_title("Validation month: total cost of fraud losses + false alarms, by threshold")
    plotting.save(fig, path)


RELIABILITY_EDGES = [0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 0.6, 0.9, 1.0]


def plot_reliability(y, p_raw, p_cal, path, min_rows: int = 50):
    """Fixed bins on log scales: most transactions score near 0, fraud lives near 1."""
    fig, ax = plotting.plt.subplots(figsize=(6.5, 5.5))
    for label, p, colour in [("raw model", p_raw, plotting.FRAUD),
                             ("after Platt calibration", p_cal, plotting.LEGIT)]:
        bins = pd.cut(p, RELIABILITY_EDGES, include_lowest=True)
        t = pd.DataFrame({"p": p, "y": y}).groupby(bins, observed=True).agg(
            predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
        t = t[(t["n"] >= min_rows) & (t["observed"] > 0)]
        ax.plot(t["predicted"].clip(lower=1e-5), t["observed"], marker="o", markersize=5,
                color=colour, label=label)
    ax.plot([1e-5, 1], [1e-5, 1], color=plotting.INK_2, linestyle="--", linewidth=1)
    ax.annotate("perfect calibration", xy=(0.03, 0.011), rotation=52, fontsize=8, color=plotting.INK_2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-5, 1.2)
    ax.set_ylim(1e-3, 1.2)
    ax.set_xlabel("Predicted fraud probability (mean in bin, log scale)")
    ax.set_ylabel("Actual fraud rate in bin (log scale)")
    ax.set_title("Calibration on the test month")
    ax.legend(loc="upper left")
    plotting.save(fig, path)


def main() -> None:
    t_start = time.time()
    plotting.setup()
    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("Building features and splitting by time ...", flush=True)
    df = add_features(pd.read_parquet(TRAIN_PARQUET))
    split = time_split(df, VALID_START_DAY, TEST_START_DAY, GAP_DAYS)
    tr, va, te = split.train, split.valid, split.test
    all_feats = model_feature_columns(df)
    raw_feats = [c for c in all_feats if c not in ENGINEERED]
    y_va, y_te = va["isFraud"].to_numpy(), te["isFraud"].to_numpy()
    amt_va = va["TransactionAmt"].to_numpy() * USD_TO_INR
    amt_te = te["TransactionAmt"].to_numpy() * USD_TO_INR
    del df

    # 1. experiments, judged on validation only
    print("Experiments (judged on the validation month):", flush=True)
    exp, fitted = run_experiments(tr, va, all_feats, raw_feats)
    best_lr = exp[exp.family == "lr"].sort_values("valid_pr_auc").iloc[-1]["name"]
    best_gbm = exp[exp.family == "lgbm"].sort_values("valid_pr_auc").iloc[-1]["name"]
    booster, feats = fitted[best_gbm]
    lr_model, _ = fitted[best_lr]
    print(f"Chosen on validation: baseline = {best_lr!r}, main model = {best_gbm!r}", flush=True)

    # 2. calibration, fitted on validation
    p_va_raw = predict_lgbm(booster, va, feats)
    p_te_raw = predict_lgbm(booster, te, feats)
    cal = PlattCalibrator().fit(p_va_raw, y_va)
    p_va, p_te = cal.predict(p_va_raw), cal.predict(p_te_raw)

    # 3. decision rules, chosen on validation
    thr_cost = best_threshold(y_va, p_va, amt_va, FALSE_ALARM_COST_INR)
    _, thr_prec = recall_at_precision(y_va, p_va, TARGET_PRECISION)
    valid_policies = policy_table(y_va, p_va, amt_va, thr_cost, thr_prec)
    candidates = valid_policies[valid_policies.policy.isin(["cost-optimal threshold", "expected-cost rule"])]
    serving_policy = candidates.sort_values("cost_inr").iloc[0]["policy"]
    print(f"Decision rule chosen on validation: {serving_policy!r} "
          f"(cost-optimal threshold = {thr_cost:.4f})", flush=True)

    # 4. ONE evaluation on test
    print(f"Evaluating on the test month with {N_BOOT} bootstrap resamples ...", flush=True)
    p_te_lr = predict_lr(lr_model, te)
    cards = te["card1"].to_numpy()
    test_models = {}
    for label, p in [(best_lr, p_te_lr), (best_gbm, p_te_raw)]:
        point = ranking_stat(y_te, p)
        boots = bootstrap(lambda y, p: ranking_stat(y, p), {"y": y_te, "p": p},
                          n_boot=N_BOOT, groups=cards, seed=SEED)
        test_models[label] = {k: interval(boots[:, i], point[i])
                              for i, k in enumerate(["pr_auc", "roc_auc", "recall_at_precision"])}
    row_boot = bootstrap(lambda y, p: pr_auc(y, p), {"y": y_te, "p": p_te_raw}, n_boot=N_BOOT, seed=SEED)
    pr_auc_row_ci = interval(row_boot, pr_auc(y_te, p_te_raw))

    test_policies = policy_table(y_te, p_te, amt_te, thr_cost, thr_prec)

    def policy_costs(y, p, amt):
        return np.array([total_cost(y, f, amt, FALSE_ALARM_COST_INR)
                         for f in policies(p, amt, thr_cost, thr_prec).values()])

    cost_boot = bootstrap(policy_costs, {"y": y_te, "p": p_te, "amt": amt_te},
                          n_boot=N_BOOT, groups=cards, seed=SEED)
    for i, name in enumerate(test_policies.policy):
        ci = interval(cost_boot[:, i], test_policies.loc[i, "cost_inr"])
        test_policies.loc[i, "cost_ci_low"] = ci["ci_low"]
        test_policies.loc[i, "cost_ci_high"] = ci["ci_high"]
    i_serv = list(test_policies.policy).index(serving_policy)
    savings = interval(cost_boot[:, 0] - cost_boot[:, i_serv],
                       test_policies.loc[0, "cost_inr"] - test_policies.loc[i_serv, "cost_inr"])

    calib = {
        "valid": {"brier_raw": brier(y_va, p_va_raw), "brier_calibrated": brier(y_va, p_va)},
        "test": {
            "brier_raw": brier(y_te, p_te_raw), "brier_calibrated": brier(y_te, p_te),
            "ece_raw": ece(y_te, p_te_raw), "ece_calibrated": ece(y_te, p_te),
            "mean_predicted_raw": float(p_te_raw.mean()),
            "mean_predicted_calibrated": float(p_te.mean()),
            "actual_fraud_rate": float(y_te.mean()),
        },
    }

    # figures
    plot_pr_curves(y_te, {best_lr: p_te_lr, best_gbm: p_te_raw}, FIGURES / "test_pr_curves.png")
    plot_cost_curve(y_va, p_va, amt_va, thr_cost, FIGURES / "valid_cost_curve.png")
    plot_reliability(y_te, p_te_raw, p_te, FIGURES / "test_calibration.png")

    # save the model and everything the API needs
    booster.save_model(str(MODELS / "lgbm.txt"), num_iteration=booster.best_iteration)
    cat_levels = {c: [str(v) for v in tr[c].cat.categories] for c in feats
                  if isinstance(tr[c].dtype, pd.CategoricalDtype)}
    importance = pd.Series(booster.feature_importance("gain", iteration=booster.best_iteration),
                           index=feats).sort_values(ascending=False)
    meta = {
        "model_name": best_gbm,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": feats,
        "categorical_levels": cat_levels,
        "float32_features": [c for c in feats if tr[c].dtype == np.float32],
        "best_iteration": int(booster.best_iteration),
        "calibrator": cal.to_dict(),
        "policy": {
            "name": serving_policy,
            "threshold": thr_cost,
            "false_alarm_cost_inr": FALSE_ALARM_COST_INR,
            "usd_to_inr": USD_TO_INR,
        },
        "history_until_day": TEST_START_DAY,
        "top_gain_features": importance.head(30).index.tolist(),
    }
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=2))
    pd.DataFrame({"TransactionID": te["TransactionID"], "p_raw": p_te_raw, "p_calibrated": p_te,
                  "p_lr": p_te_lr}).to_parquet(MODELS / "test_predictions.parquet", index=False)

    results = {
        "split": describe_split(split).reset_index().to_dict("records"),
        "n_features": {"all": len(all_feats), "raw": len(raw_feats), "engineered": len(ENGINEERED)},
        "experiments_valid": exp.to_dict("records"),
        "chosen": {"baseline": best_lr, "main": best_gbm, "serving_policy": serving_policy},
        "test_ranking": test_models,
        "test_pr_auc_row_bootstrap": pr_auc_row_ci,
        "cost_assumptions": {"usd_to_inr": USD_TO_INR, "false_alarm_cost_inr": FALSE_ALARM_COST_INR},
        "thresholds_from_valid": {"cost_optimal": thr_cost, f"precision_{TARGET_PRECISION:.0%}": thr_prec},
        "valid_policies": valid_policies.to_dict("records"),
        "test_policies": test_policies.to_dict("records"),
        "test_saving_vs_approve_all_inr": savings,
        "calibration": calib,
        "target_precision": TARGET_PRECISION,
        "n_boot": N_BOOT,
        "bootstrap_groups": "card1",
        "seconds": round(time.time() - t_start),
    }
    (REPORTS / "results.json").write_text(json.dumps(results, indent=2, default=float))
    print_summary(results)


def print_summary(r: dict) -> None:
    print("\n=== Validation (all experiments) ===")
    exp = pd.DataFrame(r["experiments_valid"])
    print(exp[["name", "valid_pr_auc", "valid_roc_auc", "valid_recall_at_precision",
               "fit_seconds"]].round(4).to_string(index=False))
    print("\n=== Test month, 95% CI (card-level bootstrap) ===")
    for name, m in r["test_ranking"].items():
        parts = [f"{k} {v['value']:.4f} [{v['ci_low']:.4f}, {v['ci_high']:.4f}]" for k, v in m.items()]
        print(f"{name}: " + "; ".join(parts))
    print("\n=== Decision rules on the test month ===")
    t = pd.DataFrame(r["test_policies"])
    t["cost_lakh"] = t["cost_inr"] / 1e5
    print(t[["policy", "cost_lakh", "flagged", "tp", "fp", "fn", "precision",
             "fraud_caught_share", "fraud_inr_caught_share"]].round(3).to_string(index=False))
    s = r["test_saving_vs_approve_all_inr"]
    # "Rs" not the rupee sign: Windows consoles writing to a file can't encode it.
    print(f"Saving vs approving everything: Rs {s['value'] / 1e5:.1f} lakh "
          f"[{s['ci_low'] / 1e5:.1f}, {s['ci_high'] / 1e5:.1f}]")
    print("\n=== Calibration (test) ===")
    print(json.dumps(r["calibration"]["test"], indent=1))
    print(f"\nDone in {r['seconds']}s")


if __name__ == "__main__":
    main()
