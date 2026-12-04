# Image used by every Kubeflow pipeline step
FROM python:3.14-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app

COPY kubeflow/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY configs ./configs
COPY data/raw/pems04.npz ./data/raw/pems04.npz
RUN mkdir -p data/processed reports artifacts
