"""Is LightGBM really better than logistic regression? A paired bootstrap on test.

Two separate confidence intervals can overlap a little even when one model is clearly
better, because each interval includes the luck of which cards landed in the test
month. A paired bootstrap resamples the SAME cards for both models and looks at the
difference, so that shared luck cancels out. If the 95% interval of the difference
stays above 0, the gap is not chance.

Run (after fraud.train):
    uv run python -m fraud.compare
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from fraud.config import MODELS, N_BOOT, REPORTS, SEED, TARGET_PRECISION, TRAIN_PARQUET
from fraud.metrics import bootstrap, interval, pr_auc, recall_at_precision


def differences(y, p_main, p_base):
    return np.array([
        pr_auc(y, p_main) - pr_auc(y, p_base),
        recall_at_precision(y, p_main, TARGET_PRECISION)[0]
        - recall_at_precision(y, p_base, TARGET_PRECISION)[0],
    ])


def main() -> None:
    preds = pd.read_parquet(MODELS / "test_predictions.parquet")
    labels = pd.read_parquet(TRAIN_PARQUET, columns=["TransactionID", "isFraud", "card1"])
    df = preds.merge(labels, on="TransactionID", how="left", validate="one_to_one")
    y, p_main, p_base = df["isFraud"].to_numpy(), df["p_raw"].to_numpy(), df["p_lr"].to_numpy()

    point = differences(y, p_main, p_base)
    boots = bootstrap(differences, {"y": y, "p_main": p_main, "p_base": p_base},
                      n_boot=N_BOOT, groups=df["card1"].to_numpy(), seed=SEED)
    out = {
        "main_minus_baseline": {
            "pr_auc": interval(boots[:, 0], point[0]),
            "recall_at_precision": interval(boots[:, 1], point[1]),
        },
        "share_of_resamples_main_better_pr_auc": float((boots[:, 0] > 0).mean()),
        "n_boot": N_BOOT,
        "bootstrap_groups": "card1",
    }
    (REPORTS / "comparison.json").write_text(json.dumps(out, indent=2))
    d = out["main_minus_baseline"]
    print(f"PR-AUC difference (main - baseline): {d['pr_auc']['value']:.4f} "
          f"[{d['pr_auc']['ci_low']:.4f}, {d['pr_auc']['ci_high']:.4f}]")
    print(f"Recall@{TARGET_PRECISION:.0%} precision difference: {d['recall_at_precision']['value']:.4f} "
          f"[{d['recall_at_precision']['ci_low']:.4f}, {d['recall_at_precision']['ci_high']:.4f}]")
    print(f"Main model better in {out['share_of_resamples_main_better_pr_auc']:.1%} of resamples")


if __name__ == "__main__":
    main()
