# VoC Insight: FastAPI service + Streamlit dashboard on ONNX Runtime (CPU, no PyTorch).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VOC_MODEL_DIR=/app/models/phobert-onnx \
    VOC_DB=/app/data/voc.db

WORKDIR /app
COPY app/requirements.txt app/requirements.txt
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

COPY app ./app
COPY reports/dataset_predictions.csv.gz reports/dataset_predictions.csv.gz
# fp32 ONNX model + tokenizer (the int8 variant is excluded in .dockerignore).
COPY models/phobert-onnx ./models/phobert-onnx

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
