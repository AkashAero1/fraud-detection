# The data: IEEE-CIS Fraud Detection

**Source:** the Kaggle competition [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) (2019), run by the IEEE Computational Intelligence Society. The data comes from Vesta Corporation, a payments company. These are real online (card-not-present) e-commerce transactions, not synthetic ones.

## Licence: what we may and may not do

The data is "Subject to Competition Rules". You must accept those rules on Kaggle before you can download it. Two parts of the rules matter here:

- **7A, Data Access and Use:** non-commercial use only, which includes academic research and education. A learning and portfolio project fits.
- **7B, Data Security:** don't publish or redistribute the data to anyone who hasn't accepted the rules.

So in this repo:

- `data/`, `models/`, and every `.csv`, `.parquet` and `.zip` file are in `.gitignore`. Only code, aggregate charts and summary numbers go on GitHub.
- Anyone who wants to reproduce the results downloads the data with their own Kaggle account.

## Files

| File | Rows | Used here? |
|---|---|---|
| `train_transaction.csv` | 590,540 | Yes. It's the only file with the label `isFraud`. |
| `train_identity.csv` | 144,233 | Yes, joined on `TransactionID`. Only 24.4% of transactions have identity info. |
| `test_transaction.csv`, `test_identity.csv` | (later period) | Not for training or scoring, since it has no labels. It could later serve as "unlabelled future traffic" for the drift check. |
| `sample_submission.csv` | | No |

We make our own train / validation / test split from the train files, **by time**.

## Columns (meanings as described by the competition host)

| Columns | What they are |
|---|---|
| `isFraud` | Label: 1 = fraud, 0 = legit |
| `TransactionDT` | Seconds since an unknown reference time, not a real date. The first value is 86,400 (one day), and the data covers about 182 days. We can get "day", "week" and "hour of day" from it, but not real calendar dates. |
| `TransactionAmt` | Amount in USD |
| `ProductCD` | Product code (5 values). Not always a physical product; it can be a service. |
| `card1`–`card6` | Payment card info: card type, category, issuing bank, country and so on. `card4` is the network (visa, mastercard…) and `card6` is debit/credit. |
| `addr1`, `addr2` | Billing region and billing country (coded) |
| `dist1`, `dist2` | Distances between things like the billing address, mailing address, ZIP code and IP location |
| `P_emaildomain`, `R_emaildomain` | Purchaser's and recipient's email domain (the recipient's is often empty) |
| `C1`–`C14` | Counts, such as how many addresses are linked to the card. The exact meanings are hidden. |
| `D1`–`D15` | Time gaps, such as days since the previous transaction. The exact meanings are hidden. |
| `M1`–`M9` | Match flags, such as whether the name on the card matches the address (T/F) |
| `V1`–`V339` | Features Vesta engineered: rankings, counts and links between entities (for example, how often a card was seen with an IP and email in 24 hours). All numeric. |
| `id_01`–`id_38`, `DeviceType`, `DeviceInfo` | Identity table: network info (IP, ISP, proxy) and device or browser signature. The names are hidden for privacy. |

Masked columns (C, D, V, id) still carry signal, but nobody outside Vesta knows exactly what they mean. That limits how far we can explain the model in business terms. See "Limits" in the README.

## How the label was made (this matters for leakage)

The host explained that a transaction is marked fraud when a **chargeback** was reported on the card. Later transactions linked to the same user account, email address or billing address are then marked fraud as well. A transaction counts as legit if nothing was reported within 120 days.

Two consequences:

1. **Fraud comes in clusters per card or user.** If we split randomly, the same card's fraud lands in both train and test, and the model scores well just by remembering cards. That's one of the main reasons we split by time.
2. **Past labels are not known at scoring time.** In production, a chargeback arrives weeks after the transaction. So a feature like "has this card had fraud before?" is only legitimate if it uses labels that would really be known by then, and the safest choice is not to use past labels at all. Our features use only past *transactions* (amounts, counts, time gaps), never past labels.

Also, some fraud is never reported (the cardholder didn't notice), so a few "legit" labels are really fraud. The host calls this a small share.
