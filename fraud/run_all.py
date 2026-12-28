"""Run the whole project from the raw Kaggle zip to every result and figure.

    uv run python -m fraud.run_all

Steps: load raw data -> explore -> train, compare, calibrate, choose a decision
rule, evaluate on test -> SHAP explanations -> drift check. Then run the tests and
start the API (see README).
"""

from __future__ import annotations

import time

from fraud import compare, data, drift, eda, explain, train


def main() -> None:
    steps = [
        ("load raw data", data.main),
        ("explore", eda.main),
        ("train and evaluate", train.main),
        ("paired comparison", compare.main),
        ("explain with SHAP", explain.main),
        ("drift check", drift.main),
    ]
    t0 = time.time()
    for name, step in steps:
        print(f"\n######## {name} ########", flush=True)
        t = time.time()
        step()
        print(f"[{name}: {time.time() - t:.0f}s]", flush=True)
    print(f"\nAll steps done in {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
