"""Spesifikasi model Paket 1 untuk pelatihan dan notebook kelompok."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    brier_score_loss,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from .config import SEED
from .customers import NUMERIC, CATEGORICAL


def split(y):
    dev, test = train_test_split(y.index, test_size=0.20, random_state=SEED, stratify=y)
    train, valid = train_test_split(
        dev, test_size=0.20, random_state=SEED, stratify=y.loc[dev]
    )
    return train, valid, test


def candidates():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=2
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=2
        )
    }


def build(clf):
    # Pipeline untuk fitur numerik
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    # Pipeline untuk fitur kategorikal
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]
    )

    # Gabungkan preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC),
            ("cat", categorical_transformer, CATEGORICAL)
        ]
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", clf)])


def metrics(y, p, ids):
    pred = p >= 0.5
    # Urutan jika skor sama mengikuti tabel prioritas di dashboard.
    top = np.lexsort((np.asarray(ids, dtype=str), -p))[:20]
    return dict(
        roc_auc=roc_auc_score(y, p),
        recall=recall_score(y, pred, zero_division=0),
        precision=precision_score(y, pred, zero_division=0),
        f1=f1_score(y, pred, zero_division=0),
        pr_auc=average_precision_score(y, p),
        brier=brier_score_loss(y, p),
        precision_at_20=float(np.mean(np.asarray(y)[top])),
    )
