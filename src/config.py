"""Konfigurasi tanpa rahasia di kode. Docker mengisi variabel lingkungan."""

import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", encoding="utf-8-sig")
DATA = ROOT / "data"
OUT = Path(os.getenv("ARTIFACT_DIR", ROOT / "artifacts")).resolve()
OUT.mkdir(parents=True, exist_ok=True)
CSV = DATA / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CIS = "SL_CIS_Residential_nbn.pdf"
TERMS = "SL-Residential-Standard-Form-of-Agreement.pdf"
TRACKING = (
    os.getenv("MLFLOW_TRACKING_URI") or "sqlite:///" + (OUT / "mlflow.db").as_posix()
)
QDRANT = os.getenv("QDRANT_URL", "")
EMBEDDER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_NAME = "TelcoChurn"
SEED = 42
HIGH, MID = 0.70, 0.40
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
