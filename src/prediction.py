"""Skor dihitung oleh model yang sama untuk antrean dan detail individu."""

from functools import lru_cache
import joblib
import numpy as np
from .config import OUT, HIGH, MID
from .customers import FEATURES, NUMERIC, CATEGORICAL
from .database import cohort

LABEL = dict(
    tenure="Masa berlangganan",
    MonthlyCharges="Tagihan bulanan",
    TotalCharges="Total tagihan",
    PhoneService="Telepon",
    MultipleLines="Multi-saluran",
    InternetService="Internet",
    OnlineSecurity="Keamanan online",
    OnlineBackup="Backup online",
    DeviceProtection="Proteksi perangkat",
    TechSupport="Dukungan teknis",
    StreamingTV="Streaming TV",
    StreamingMovies="Streaming film",
    Contract="Kontrak",
    PaperlessBilling="Tagihan digital",
    PaymentMethod="Pembayaran",
)
TERMS_ID = {
    "Month-to-month": "Bulanan",
    "One year": "1 tahun",
    "Two year": "2 tahun",
    "Yes": "Ya",
    "No": "Tidak",
    "No internet service": "Tanpa internet",
    "No phone service": "Tanpa telepon",
    "Fiber optic": "Fiber optik",
    "Electronic check": "Cek elektronik",
    "Mailed check": "Cek via pos",
    "Bank transfer (automatic)": "Transfer otomatis",
    "Credit card (automatic)": "Kartu kredit otomatis",
}


def show_value(field, v):
    if field == "tenure":
        return f"{v} bulan"
    if field in ("MonthlyCharges", "TotalCharges"):
        return f"{v:.2f}".replace(".", ",")
    return TERMS_ID.get(v, v)


@lru_cache(maxsize=1)
def bundle(stamp):
    return joblib.load(OUT / "model.joblib")


def loaded():
    return bundle((OUT / "model.joblib").stat().st_mtime_ns)


def get_risk_level(probability):
    if probability >= HIGH:
        return "Tinggi"
    if probability >= MID:
        return "Sedang"
    return "Rendah"


def daftar_prioritas(top_n=None):
    """Urutkan kelompok simulasi, gunakan ID untuk skor yang sama."""
    if top_n is not None and (type(top_n) is not int or top_n < 0):
        raise ValueError("top_n harus berupa bilangan bulat nonnegatif")
    customers = cohort()
    if customers.empty:
        return customers.assign(probability=[], risk_level=[])
    churn_pipeline = loaded()["model"]
    customers["probability"] = churn_pipeline.predict_proba(customers[FEATURES])[:, 1].astype(float)
    customers["risk_level"] = customers["probability"].map(get_risk_level)
    result = customers.sort_values(
        ["probability", "customerID"], ascending=[False, True], ignore_index=True
    )
    return result if top_n is None else result.head(top_n)


@lru_cache(maxsize=1)
def explainer(stamp):
    import shap

    content = bundle(stamp)
    model = content["model"]
    preprocessor = model.named_steps["preprocessor"]
    best_model = model.named_steps["classifier"]
    background = preprocessor.transform(content["background"])
    return shap.Explainer(
        best_model, background, feature_names=preprocessor.get_feature_names_out()
    )


def grouped_shap(features, stamp):
    """Kembalikan kontribusi setiap kolom asli untuk kelas churn."""
    pre = bundle(stamp)["model"].named_steps["preprocessor"]
    values = np.asarray(explainer(stamp)(pre.transform(features)).values)
    if values.ndim == 3:  # Random Forest menghasilkan kontribusi tiap kelas
        values = values[:, :, 1]
    encoder = pre.named_transformers_["cat"].named_steps["encoder"]
    widths = [1] * len(NUMERIC) + [len(levels) for levels in encoder.categories_]
    if sum(widths) != values.shape[1] or len(widths) != len(FEATURES):
        raise ValueError("Dimensi fitur SHAP tidak cocok dengan pipeline")
    return np.add.reduceat(values, np.cumsum([0] + widths[:-1]), axis=1)


def predict_churn(customer_id):
    customer = cohort(customer_id)
    if customer.empty:
        raise KeyError("ID tidak ada di kelompok simulasi")
    stamp = (OUT / "model.joblib").stat().st_mtime_ns
    churn_pipeline = bundle(stamp)["model"]
    features = customer[FEATURES]
    probability = float(churn_pipeline.predict_proba(features)[0, 1])
    customer_shap = grouped_shap(features, stamp)[0]
    top_indices = np.argsort(-np.abs(customer_shap), kind="stable")[:5]
    top_factors = []
    for index in top_indices:
        key = FEATURES[index]
        value = float(customer_shap[index])
        top_factors.append(
            {
                "field": key,
                "label": LABEL[key],
                "value": show_value(key, features.iloc[0][key]),
                "impact": value,
                "direction": "naik" if value > 0 else "turun" if value < 0 else "tetap",
            }
        )
    return {
        "customer_id": customer_id,
        "probability": probability,
        "risk_level": get_risk_level(probability),
        "top_factors": top_factors,
    }
