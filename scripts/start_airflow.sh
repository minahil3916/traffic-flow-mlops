#!/usr/bin/env bash
# Run Airflow in GitHub Codespaces. Start from the repository root.
set -euo pipefail
cd "$(dirname "$0")/.."

export PROJECT_DIR="$PWD"
export PROJECT_PYTHON="$(command -v python)"
export DRIFT_PYTHON="$HOME/drift-venv/bin/python"
export KFP_PYTHON="$HOME/kfp-venv/bin/python"
export KFP_ENDPOINT="${KFP_ENDPOINT:-http://127.0.0.1:8081}"
export AIRFLOW_HOME="$HOME/airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/airflow/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=false
export AIRFLOW__CORE__PARALLELISM=2
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000}"
VERSION=3.4.0

python -m pip install -q uv
if [ ! -x "$HOME/airflow-venv/bin/airflow" ]; then
  echo "Installing Airflow (first run only)..."
  python -m uv venv -q -p 3.12 "$HOME/airflow-venv"
  python -m uv pip install -q -p "$HOME/airflow-venv/bin/python" "apache-airflow==$VERSION" \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-$VERSION/constraints-3.12.txt"
fi
if [ ! -x "$DRIFT_PYTHON" ]; then
  echo "Installing Evidently (first run only)..."
  python -m uv venv -q -p 3.12 "$HOME/drift-venv"
  python -m uv pip install -q -p "$DRIFT_PYTHON" -r src/monitoring/requirements.txt
fi

export PATH="$HOME/airflow-venv/bin:$PATH"
exec airflow standalone
