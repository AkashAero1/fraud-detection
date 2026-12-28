"""The loader joins identity info, sorts by time and works from the zip."""

import zipfile

import pandas as pd

from fraud.data import read_raw


def _write_fake_zip(raw_dir):
    trans = pd.DataFrame({
        "TransactionID": [3, 1, 2],
        "isFraud": [0, 1, 0],
        "TransactionDT": [300, 100, 200],
        "TransactionAmt": [10.5, 99.99, 3.0],
        "ProductCD": ["W", "C", "W"],
        "card1": [111, 222, 111],
    })
    ident = pd.DataFrame({"TransactionID": [1], "id_01": [-5.0], "DeviceType": ["mobile"]})
    with zipfile.ZipFile(raw_dir / "ieee-fraud-detection.zip", "w") as zf:
        zf.writestr("train_transaction.csv", trans.to_csv(index=False))
        zf.writestr("train_identity.csv", ident.to_csv(index=False))


def test_read_raw_from_zip(tmp_path):
    _write_fake_zip(tmp_path)
    df = read_raw("train", raw_dir=tmp_path)

    assert df["TransactionDT"].tolist() == [100, 200, 300]  # sorted by time
    assert df["TransactionID"].tolist() == [1, 2, 3]
    assert df["has_identity"].tolist() == [1, 0, 0]
    assert df.loc[0, "DeviceType"] == "mobile"
    assert pd.isna(df.loc[1, "DeviceType"])
    assert isinstance(df["ProductCD"].dtype, pd.CategoricalDtype)
    assert df["TransactionAmt"].tolist() == [99.99, 3.0, 10.5]  # cents kept exactly
