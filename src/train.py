"""Latih 3 kandidat, pilih berdasarkan ROC-AUC validasi, uji pemenang sekali."""

import json
import os
import joblib
import numpy as np
from sklearn.metrics import confusion_matrix
from .config import MODEL_NAME, OUT, SEED, TRACKING, MID, HIGH
from .customers import FEATURES, clean
from .database import store
from .modeling import build, candidates, metrics, split


def train():
    import mlflow
    import mlflow.sklearn
    from importlib.metadata import version
    from mlflow.models import infer_signature

    mlflow.set_tracking_uri(TRACKING)
    name = "Retensi Telco"
    if not mlflow.get_experiment_by_name(name):
        local = (OUT / "runs").as_uri() if TRACKING.startswith("sqlite:") else None
        mlflow.create_experiment(name, artifact_location=local)
    mlflow.set_experiment(name)
    frame, audit = clean()
    y = frame.Churn.eq("Yes").astype(int)
    x = frame[FEATURES]
    tr, va, te = split(y)
    report = {
        "audit": audit,
        "split": {"train": len(tr), "valid": len(va), "test": len(te)},
        "seed": SEED,
        "features": FEATURES,
        "candidates": {},
    }
    fitted = {}
    best = None
    for title, clf in candidates().items():
        print("Melatih", title, flush=True)
        with mlflow.start_run(run_name=title) as run:
            pipe = build(clf).fit(x.loc[tr], y.loc[tr])
            scores = metrics(
                y.loc[va], pipe.predict_proba(x.loc[va])[:, 1], frame.loc[va, "customerID"]
            )
            params = {k: v for k, v in clf.get_params().items() if v is not None}
            mlflow.log_params(
                {
                    "algorithm": title,
                    **params,
                    **report["split"],
                    "seed": SEED,
                    "source_sha256": audit["sha256"],
                    "threshold": 0.5,
                    "priority_medium": MID,
                    "priority_high": HIGH,
                    "n_features": len(FEATURES),
                    "numeric_transform": "median + standard scaling",
                    "categorical_transform": "most frequent + one-hot",
                    "selection_metric": "valid_roc_auc",
                }
            )
            mlflow.log_metrics({"valid_" + k: float(v) for k, v in scores.items()})
            mlflow.log_dict(audit, "audit.json")
            fitted[title] = pipe
            report["candidates"][title] = {**scores, "run_id": run.info.run_id}
            if (
                best is None
                or scores["roc_auc"] > report["candidates"][best]["roc_auc"]
            ):
                best = title
    winner = fitted[best]
    p = winner.predict_proba(x.loc[te])[:, 1]
    report.update(
        winner=best,
        test=metrics(y.loc[te], p, frame.loc[te, "customerID"]),
        matrix=confusion_matrix(y.loc[te], p >= 0.5).tolist(),
        baseline=float(y.loc[te].mean()),
    )
    with mlflow.start_run(run_id=report["candidates"][best]["run_id"]):
        mlflow.log_metrics({"test_" + k: float(v) for k, v in report["test"].items()})
        mlflow.set_tag("selection", "ROC-AUC validasi tertinggi")
        deps = [
            f"{lib}=={version(lib)}"
            for lib in (
                "scikit-learn",
                "numpy",
                "pandas",
                "xgboost",
                "cloudpickle",
                "scipy",
            )
        ]
        signature = infer_signature(
            x.loc[va].head(10), winner.predict(x.loc[va].head(10))
        )
        logged = mlflow.sklearn.log_model(
            winner, name="classifier", signature=signature, pip_requirements=deps
        )
        reg = mlflow.register_model(logged.model_uri, MODEL_NAME)
        client = mlflow.tracking.MlflowClient()
        report["registered_version"] = str(reg.version)
        report["model_uri"] = f"models:/{MODEL_NAME}/{reg.version}"
        registered = mlflow.sklearn.load_model(report["model_uri"])
        np.testing.assert_allclose(registered.predict_proba(x.loc[te])[:, 1], p)
        mlflow.log_dict(report, "report.json")
        client.set_registered_model_alias(MODEL_NAME, "champion", reg.version)
    store(frame, frame.loc[te, "customerID"])
    # Ekspor versi yang baru dibaca dari registry ke volume bersama aplikasi.
    joblib.dump(
        {
            "model": registered,
            "background": x.loc[tr].sample(100, random_state=SEED),
            "version": str(reg.version),
        },
        OUT / "model.tmp",
        compress=3,
    )
    os.replace(OUT / "model.tmp", OUT / "model.joblib")
    (OUT / "report.json").write_text(
        json.dumps(report, indent=2, default=float), encoding="utf-8"
    )
    print("Model terpilih:", best, report["test"], flush=True)
    return report


if __name__ == "__main__":
    train()
