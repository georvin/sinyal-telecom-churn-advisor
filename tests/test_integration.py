"""Kontrak antarbagian dari data mentah sampai pemeringkatan dan SHAP."""

import json
import numpy as np
import pandas as pd
import pytest

from src.config import CSV, OUT
from src.customers import clean, FEATURES, NUMERIC
from src.database import cohort, database_url
from src.modeling import split, candidates
from src.prediction import daftar_prioritas, predict_churn, loaded, grouped_shap, explainer


def test_input_integrity(tmp_path):
    raw = pd.read_csv(CSV, dtype=str, keep_default_na=False).head(6)
    path = tmp_path / "sampel.csv"
    pd.concat([raw, raw.head(1)]).to_csv(path, index=False)
    frame, audit = clean(path)
    assert len(frame) == 6 and audit["duplicate_rows_removed"] == 1
    for field, value in [
        ("TotalCharges", " "),
        ("MonthlyCharges", "inf"),
        ("customerID", raw.loc[1, "customerID"]),
        ("Churn", "unknown"),
    ]:
        malformed = raw.copy()
        malformed.loc[0, field] = value
        malformed.to_csv(path, index=False)
        with pytest.raises(ValueError):
            clean(path)


def test_database_configuration(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    for key, value in {"HOST": "postgres", "USER": "test", "NAME": "db", "PORT": "5432"}.items():
        monkeypatch.setenv("DB_" + key, value)
    monkeypatch.delenv("DB_PASSWORD", raising=False)
    with pytest.raises(ValueError, match="DB_PASSWORD"):
        database_url()
    monkeypatch.setenv("DB_PASSWORD", "test@:/#")
    assert database_url().password == "test@:/#"
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    assert database_url().get_backend_name() == "sqlite"


def test_paket_1_configuration():
    models = candidates()
    assert models["Random Forest"].n_estimators == 200
    assert models["Logistic Regression"].class_weight == "balanced"
    assert models["XGBoost"].max_depth == 4 and models["XGBoost"].learning_rate == 0.05
    assert not set(FEATURES) & {"Churn", "customerID", "gender", "SeniorCitizen", "Partner", "Dependents"}
    frame, _ = clean()
    tr, va, _ = split(frame.Churn.eq("Yes").astype(int))
    bundle = loaded()
    assert len(bundle["background"]) == 100
    assert set(bundle["background"].index) <= set(tr)
    pipeline = bundle["model"]
    scaler = pipeline["preprocessor"].named_transformers_["num"]["scaler"]
    np.testing.assert_allclose(scaler.mean_, frame.loc[tr, NUMERIC].mean())
    unseen = frame.loc[va[:1], FEATURES].copy()
    unseen["PaymentMethod"] = "Metode baru"
    assert np.isfinite(pipeline.predict_proba(unseen)).all()
    for idx in (tr[0], va[0]):
        cid = frame.loc[idx, "customerID"]
        assert cohort(cid).empty
        with pytest.raises(KeyError):
            predict_churn(cid)


def test_top_customers_match_report():
    data, _ = clean()
    report = json.loads((OUT / "report.json").read_text())
    ranked = daftar_prioritas(20)
    assert len(ranked) == 20
    assert daftar_prioritas(0).empty
    with pytest.raises(ValueError):
        daftar_prioritas(-1)
    labels = data.set_index("customerID").loc[ranked.customerID, "Churn"]
    assert labels.eq("Yes").mean() == pytest.approx(report["test"]["precision_at_20"])
    assert predict_churn(ranked.iloc[0].customerID)["customer_id"] == ranked.iloc[0].customerID


def test_shap_groups_preserve_contributions():
    sample = daftar_prioritas(3)[FEATURES]
    stamp = (OUT / "model.joblib").stat().st_mtime_ns
    grouped = grouped_shap(sample, stamp)
    assert grouped.shape == (3, len(FEATURES))
    encoded = loaded()["model"]["preprocessor"].transform(sample)
    values = explainer(stamp)(encoded).values
    if values.ndim == 3:
        values = values[:, :, 1]
    np.testing.assert_allclose(grouped.sum(axis=1), values.sum(axis=1), atol=1e-6)
    factors = predict_churn(daftar_prioritas(1).iloc[0].customerID)["top_factors"]
    assert len({f["field"] for f in factors}) == 5
    np.testing.assert_allclose([abs(f["impact"]) for f in factors],
                               sorted(abs(grouped[0]), reverse=True)[:5], atol=1e-6)
