# Dua target dengan lingkungan identik untuk pemuatan artefak scikit-learn.
FROM python:3.11-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 HF_HOME=/opt/models \
    MLFLOW_DISABLE_TELEMETRY=true HF_HUB_DISABLE_TELEMETRY=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-semantic.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 && \
    pip install -r requirements.txt -r requirements-semantic.txt
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',device='cpu')"
COPY src/ src/

FROM base AS pipeline
COPY data/ data/
COPY tests/ tests/
COPY app.py .
COPY .streamlit/config.toml .streamlit/config.toml
CMD ["python","-m","src.pipeline"]

FROM base AS app
COPY .streamlit/config.toml .streamlit/config.toml
COPY app.py .
EXPOSE 8501
CMD ["python","-m","streamlit","run","app.py","--server.address=0.0.0.0","--server.port=8501","--server.headless=true"]
