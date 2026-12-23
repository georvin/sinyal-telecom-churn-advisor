"""Pembersihan CSV dan audit data. Label hanya untuk evaluasi."""

import hashlib
import numpy as np
import pandas as pd

from .config import CSV

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL
REQUIRED = [
    "customerID",
    "Churn",
    "gender",
    "Partner",
    "Dependents",
    "SeniorCitizen",
] + FEATURES


def clean(path=CSV):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if set(frame.columns) != set(REQUIRED):
        raise ValueError("Struktur kolom tidak sesuai CSV mentor")
    n = len(frame)
    frame = (
        frame.apply(lambda col: col.str.strip())
        .drop_duplicates()
        .reset_index(drop=True)
    )
    for col in NUMERIC + ["SeniorCitizen"]:
        frame[col] = pd.to_numeric(frame[col].replace("", None), errors="raise")
    blank = frame.TotalCharges.isna()
    if (blank & frame.tenure.ne(0)).any():
        raise ValueError("Tagihan kumulatif kosong untuk pelanggan lama")
    frame.loc[blank, "TotalCharges"] = 0.0
    if (
        frame.isna().any().any()
        or frame.eq("").any().any()
        or not frame.customerID.is_unique
        or not frame.Churn.isin(["Yes", "No"]).all()
        or not np.isfinite(frame[NUMERIC]).all().all()
        or not frame.SeniorCitizen.isin([0, 1]).all()
        or (frame[NUMERIC] < 0).any().any()
    ):
        raise ValueError("ID duplikat atau isi CSV tidak valid")
    audit = dict(
        rows_raw=n,
        rows_clean=len(frame),
        duplicate_rows_removed=n - len(frame),
        new_accounts_zero_charge=int(blank.sum()),
        churn_yes=int(frame.Churn.eq("Yes").sum()),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    return frame, audit
