"""Traffic forecasting pipeline: validate, preprocess, check drift, retrain if needed."""
import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.providers.standard.operators.python import BranchPythonOperator
from airflow.sdk import DAG, Param

PROJECT_DIR = Path(os.getenv("PROJECT_DIR", Path(__file__).resolve().parents[2]))
# Airflow and Evidently run in their own environments, separate from the model code
PYTHON = os.getenv("PROJECT_PYTHON", "python")
DRIFT_PYTHON = os.getenv("DRIFT_PYTHON", PYTHON)
KFP_PYTHON = os.getenv("KFP_PYTHON", PYTHON)

sys.path.append(str(PROJECT_DIR))
from src.monitoring.decision import TRAIN, choose_branch  # noqa: E402

# The candidate never overwrites the model that is currently deployed
CANDIDATE = {
    "PIPELINE_MODEL_PATH": "artifacts/candidate/random_forest.joblib",
    "PIPELINE_GATE_REPORT": "artifacts/candidate/quality_gate.json",
    "PIPELINE_RESULTS_PATH": "artifacts/candidate/random_forest_results.csv",
}
DRIFT_STATUS = PROJECT_DIR / "reports" / "drift" / "drift_status.json"


def log_failure(context):
    logging.error(
        "Task %s failed: %s", context["task_instance"].task_id, context.get("exception")
    )


def decide(params):
    branch = choose_branch(DRIFT_STATUS, params["force_retrain"])
    if branch == TRAIN and params["engine"] == "kubeflow":
        branch = "trigger_kubeflow"
    logging.info("Next task: %s", branch)
    return branch


def step(task_id, command, **kwargs):
    return BashOperator(
        task_id=task_id,
        bash_command=command,
        cwd=str(PROJECT_DIR),
        append_env=True,
        **kwargs,
    )


with DAG(
    dag_id="traffic_flow_ml_pipeline",
    description="Scheduled validation, drift check and conditional retraining",
    start_date=datetime(2026, 11, 21),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    default_args={
        "retries": 2,
        "retry_delay": timedelta(seconds=30),
        "on_failure_callback": log_failure,
    },
    params={
        "simulate_drift": Param(False, type="boolean"),
        "force_retrain": Param(False, type="boolean"),
        "sample_size": Param(150000, type="integer", minimum=100),
        # Where retraining runs: in this Airflow machine, or as a Kubeflow pipeline
        "engine": Param("local", type="string", enum=["local", "kubeflow"]),
    },
    tags=["traffic", "mlops", "forecasting"],
) as dag:
    ingest = step(
        "ingest_data",
        f"test -f data/raw/pems04.npz || {PYTHON} -m dvc pull -r dagshub-s3 data/raw/pems04.npz.dvc",
    )
    # Bad data will not fix itself, so validation is not retried
    validate = step("validate_data", f"{PYTHON} -m src.data.validation", retries=0)
    split = step("split_dataset", f"{PYTHON} src/data/split_data.py")
    normalize = step("normalize_dataset", f"{PYTHON} src/data/normalize_data.py")
    sequences = step("create_sequences", f"{PYTHON} src/data/create_sequences.py")
    drift = step(
        "detect_data_drift",
        f"{DRIFT_PYTHON} -m src.monitoring.monitor"
        "{% if params.simulate_drift %} --simulate{% endif %}",
    )
    branch = BranchPythonOperator(task_id="retraining_decision", python_callable=decide)
    skip = EmptyOperator(task_id="skip_retraining")
    train = step(
        "train_candidate",
        f"{PYTHON} src/models/random_forest.py",
        env={**CANDIDATE, "TRAIN_SAMPLE_SIZE": "{{ params.sample_size }}"},
    )
    # A failed quality gate stops the run, so the model is never registered
    gate = step("quality_gate", f"{PYTHON} -m src.models.evaluate", env=CANDIDATE, retries=0)
    register = step("register_model", f"{PYTHON} -m src.models.register", env=CANDIDATE)

    kubeflow = step(
        "trigger_kubeflow",
        f"{KFP_PYTHON} kubeflow/run_pipeline.py --wait --sample-size {{{{ params.sample_size }}}}",
        retries=1,
    )

    ingest >> validate >> split >> normalize >> sequences >> drift >> branch
    branch >> [train, kubeflow, skip]
    train >> gate >> register
