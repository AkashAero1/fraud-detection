# Payments fraud detection

A classic machine-learning project on real online card payments ([IEEE-CIS](https://www.kaggle.com/competitions/ieee-fraud-detection), 590,540 transactions, 3.5% fraud). It covers a time-based split, leak-free per-card and per-user history features, a logistic regression baseline vs LightGBM, class weights vs resampling, PR-AUC with bootstrap confidence intervals, a cost-based decision rule in rupees, calibration, SHAP explanations, a FastAPI scoring service and a drift check.

## Problem

An online payment arrives. Should it be approved or sent for review? Missing a fraud loses the whole amount (a chargeback). A false alarm costs reviewer time and annoys a real customer. Fraud is rare (3.5%), changes over time and comes in clusters per card, and labels arrive weeks late. Those four facts shape every choice below.

## Data

[IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection): real card-not-present transactions from Vesta, about 182 days, 434 columns (amount, product, card, address, email domains, masked count, time-gap and match features, 339 Vesta-engineered features, and device/network identity info for 24% of rows). Use is non-commercial only and redistribution is forbidden, so the data is not in this repo. [DATA.md](DATA.md) covers the licence, every column group and how the labels were made.

## Method

1. **Split by time, never randomly:** train on days 1–120 (414,542 rows), tune on days 121–150 (83,571), and evaluate on days 151–182 (92,427). Everything tuned (early stopping, calibration, the decision rule) uses validation only.
2. **Leak-free history features** for each card and each rebuilt user id (card + billing region + first-seen day): counts in the last 1 hour, 1 day, 7 days and 30 days, 30-day average amount and this amount vs it, time since the previous transaction, and "new email or region for this card". Each uses only strictly earlier transactions, never labels; tests delete future rows and flip labels to prove it.
3. **Models:** logistic regression baseline vs LightGBM; no imbalance fix vs class weights vs SMOTE (LR) vs undersampling (LightGBM). 7 experiments, judged on validation PR-AUC.
4. **Calibration:** Platt scaling fitted on validation.
5. **Decision by cost:** a missed fraud costs its amount in ₹ (at an assumed ₹88/USD); a false alarm costs an assumed ₹500. Compare threshold 0.5, the cost-optimal threshold and a per-transaction expected-cost rule.
6. **Evaluation on the test month**, with 95% confidence intervals from a bootstrap that resamples whole cards (fraud clusters per card, so a row bootstrap is too optimistic).
7. **Explanations:** SHAP, global and per transaction.
8. **Serving:** FastAPI `/score` with a history store that reproduces the training features exactly (tested), plus a PSI drift check.

## Results

All numbers come from `uv run python -m fraud.run_all` (see `reports/results.json` and `reports/comparison.json`).

**Ranking quality on the test month** (95% CI, card-level bootstrap, 1,000 resamples):

| | Logistic regression | LightGBM |
|---|---|---|
| **PR-AUC** (random = 0.035) | 0.454 (0.391–0.514) | **0.560 (0.510–0.612)** |
| Recall at 80% precision | 25.3% (18.4–32.4%) | **35.6% (29.5–43.2%)** |
| ROC-AUC | 0.868 (0.850–0.887) | 0.900 (0.886–0.914) |

**LightGBM's lead is real:** a paired bootstrap (same resampled cards for both models) puts the PR-AUC difference at **+0.106 (95% CI 0.070–0.147)**, and LightGBM won in all 1,000 resamples. LightGBM scored 0.644 on validation, so expect it to decay as time moves on.

![Precision-recall curves](reports/figures/test_pr_curves.png)

**All experiments on the validation month** (PR-AUC): LR 0.434 · LR + class weights 0.425 · LR + SMOTE 0.429 · LightGBM on raw columns 0.635 · **LightGBM + our features 0.644** · LightGBM + class weights 0.641 · LightGBM + undersampling 0.607. The model family matters far more than the imbalance trick. The history features and class weights change the score by 0.01 or less, which is close to run-to-run noise.

**Decisions on the test month** (cost = missed fraud ₹ + ₹500 per false alarm):

| Rule (chosen on validation) | Total cost | Flagged | Fraud caught | Fraud ₹ caught | Precision |
|---|---|---|---|---|---|
| Approve everything | ₹429 lakh | 0 | 0% | 0% | – |
| Threshold 0.5 | ₹298 lakh | 1,675 | 40% | 31% | 76% |
| Cost-optimal threshold (0.038) | ₹140 lakh | 12,122 | 77% | 79% | 20% |
| **Expected-cost rule** (review if p × amount > (1 − p) × ₹500) | **₹109 lakh** | 11,308 | 70% | **85%** | 20% |

Under these cost assumptions, the expected-cost rule saves **₹320 lakh (95% CI ₹253–403 lakh)** over approving everything. It flags 12% of traffic, though, which is too much for human review. See Limits.

**Calibration:** the raw model was overconfident (mean prediction 1.51% vs a true 3.48%). After Platt scaling: mean 3.51%, expected calibration error 0.020 → 0.0024, PR-AUC unchanged. It matters: with raw probabilities, the same expected-cost rule would cost ₹220 lakh instead of ₹109 lakh.

![Calibration](reports/figures/test_calibration.png)

**Explanations:** the top SHAP features are the masked counts C13, C1 and C14, the card and region codes, the email domain, the card's 30-day average amount (one of ours) and the amount. Each API response lists the top 3 reasons and a short reviewer note.

![SHAP summary](reports/figures/shap_beeswarm.png)

**Drift:** PSI flags `id_31`, the browser version (0.75 in the last test week: training saw Chrome 63, that week mostly Chrome 66), and puts `D15`, a "days since" counter that grows over time, on watch (0.14).

**Training/serving skew:** the API reproduces the offline pipeline's probability for real test transactions, to all 6 decimals it returns. Getting there meant fixing two real bugs (32-bit float rounding and float summation order) that moved values across tree split thresholds. Tests now require the history features to be exactly equal and the probabilities to agree within rounding.

## Limits

- One dataset and one 6-month period. Many columns are masked, which limits how much the explanations mean in business terms.
- The costs (₹88/USD, ₹500 per false alarm) are assumptions. A real policy needs several actions (approve / OTP / review / block) and a review-capacity limit.
- Labels are imperfect: some fraud is never reported, and Vesta marks later transactions on a fraudulent account as fraud too.
- The model relies on card and region codes, so it probably does better on returning cards than on new ones. That gap is not measured.
- The test month was scored twice: the first run exposed the rounding bug above, and everything was rerun after the fix (PR-AUC 0.565 before, 0.560 after). No choice was made from test results.
- Scoring takes about 0.25 seconds per transaction on a laptop CPU, mostly computing SHAP reasons. That is fine for a demo but slow for live payments.
- LightGBM settings are sensible defaults, not a tuned search.

## How to run

You need Python 3.12, [uv](https://docs.astral.sh/uv/) and a Kaggle account.

1. **Get the data.** Sign in to Kaggle, open the [competition](https://www.kaggle.com/competitions/ieee-fraud-detection/rules), click *Late Submission* and accept the rules. Then download `ieee-fraud-detection.zip` from the *Data* tab into `data/raw/` and don't unzip it. The rules forbid redistributing the data, so it is not in this repo.
2. **Install:** `uv sync`
3. **Run everything:** `uv run python -m fraud.run_all`. This loads the raw data, explores it, trains and compares the models, evaluates on test, explains with SHAP and checks drift. Takes about 25 minutes on a laptop CPU.
4. **Test:** `uv run pytest`. This runs 31 tests, including leakage tests on the features and a check that the API reproduces the training pipeline's predictions.
5. **Serve:** `uv run uvicorn fraud.api:app --port 8000`, then open http://127.0.0.1:8000/docs. Start-up takes 5–25 seconds while it loads the past transactions into the history store.

Each step can also run on its own: `python -m fraud.data`, `fraud.eda`, `fraud.split`, `fraud.train`, `fraud.compare`, `fraud.explain`, `fraud.drift`.

### Example request

```bash
curl -X POST http://127.0.0.1:8000/score -H "Content-Type: application/json" \
  -d '{"transaction": {"TransactionDT": 13100000, "TransactionAmt": 117.0, "ProductCD": "W",
       "card1": 13926, "card4": "visa", "card6": "credit", "addr1": 315.0, "D1": 14.0,
       "P_emaildomain": "gmail.com", "C1": 1.0}, "record": false}'
```

The response has the calibrated fraud probability, the decision (`approve` or `review`) with the rule that made it, the top SHAP reasons and a short note for the reviewer. Missing fields are allowed, but this short example scores as risky mainly *because* most fields are missing.

## Project layout

| Path | What it does |
|---|---|
| `fraud/data.py` | Reads the Kaggle zip, joins the identity table, sorts by time, saves a compact parquet file |
| `fraud/eda.py` | Exploration charts and numbers (`reports/eda_summary.json`) |
| `fraud/split.py` | Train / validation / test split **by time** |
| `fraud/features.py` | Past-only history features per card and per rebuilt user id |
| `fraud/models.py` | Logistic regression pipeline, LightGBM, class weights, SMOTE, undersampling |
| `fraud/metrics.py` | PR-AUC, recall at a fixed precision, cost curve, cost-optimal threshold, (cluster) bootstrap |
| `fraud/calibration.py` | Platt scaling, Brier score, reliability table, ECE |
| `fraud/train.py` | Runs every experiment on validation, calibrates, picks the decision rule, evaluates on test |
| `fraud/compare.py` | Paired bootstrap: is LightGBM really better than logistic regression? |
| `fraud/explain.py` | SHAP global and per-transaction explanations |
| `fraud/serving.py` | History store + scorer used by the API (same feature logic as training) |
| `fraud/api.py` | FastAPI: `/score`, `/drift`, `/health` |
| `fraud/drift.py` | Population Stability Index per feature, this week vs training |
| `fraud/reasons.py` | Plain-English names for the features |
| `fraud/reviewer_note.py` | Plain-English note for a human reviewer, built from the SHAP reasons |
| `fraud/run_all.py` | Runs every step in order |
| `fraud/config.py` | Paths, split days and cost assumptions |
| `tests/` | Split, features (leakage), metrics, online-vs-offline features, API |
| `DATA.md` | Licence, files, columns, how the labels were made |
