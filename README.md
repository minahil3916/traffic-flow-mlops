# Traffic Flow Forecasting and Congestion Prediction (MLOps)

Forecasts traffic flow 15 minutes ahead for 307 road sensors (PEMS04) and raises an alert when predicted flow exceeds a capacity threshold. The project covers the full MLOps lifecycle: versioned data, tracked experiments, a quality gate, orchestrated retraining, a containerised API, AWS deployment with rollback, Kubernetes, and monitoring.

**Repository:** https://github.com/minahil3916/traffic-flow-mlops  |  **DagsHub:** https://dagshub.com/minahil3916/traffic-flow-mlops

Full report, architecture diagram, risks, security and cost: [`docs/REPORT.md`](docs/REPORT.md). Step-by-step commands: [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

## Data and model

| Item | Value |
|---|---|
| Dataset | PEMS04: 307 sensors, 16,992 steps at 5 minutes, features flow, occupancy, speed (about 59 days) |
| Split | Chronological train / validation / test |
| Input | Last 12 steps (1 hour) of flow, occupancy and speed per sensor |
| Output | Flow per sensor 15 minutes ahead |
| Model | Random Forest, compared with a persistence baseline |

| Model | Validation MAE | Test MAE | Test RMSE |
|---|---:|---:|---:|
| Persistence baseline | 24.58 | 25.47 | 40.15 |
| Random Forest (deployed, version `7dd397ca362b`) | 21.27 | 22.07 | 34.70 |

## Architecture

```text
 DVC + DagsHub (data)        Airflow (daily)                       MLflow (runs, registry)
        |                         |                                      ^
        v                         v                                      |
   validate (Pandera) -> split -> normalize -> sequences -> drift (Evidently)
                                                              |
                                          drift or forced?  --+-- no -> skip
                                                              | yes
                                         train candidate (local, or Kubeflow pipeline)
                                                              |
                                              quality gate (evaluate.py)
                                               fail -> stop       pass -> register (alias "approved")
                                                                          |
 GitHub Actions: Ruff, pip-audit, tests -> deploy.yml (checks gate report, builds, pushes to ECR)
                                                                          |
                          AWS: S3 (model) -> ECR (image) -> EC2 (Flask API, port 8000) -> CloudWatch
                          Local: Docker Compose (API, Prometheus, Grafana, drift exporter), Kubernetes (kind)
```

## Components

| Area | Where |
|---|---|
| Data validation (Pandera) | `src/data/validation.py` |
| Preprocessing, training, tuning | `src/data/`, `src/models/random_forest.py`, `src/models/tune.py` |
| Quality gate | `src/models/evaluate.py`, thresholds in `configs/pipeline_config.yaml` |
| Model registry | `src/models/register.py` (model `traffic-flow-rf`, alias `approved`) |
| DVC pipeline | `dvc.yaml`, `dvc.lock` |
| Feature store (Feast) and skew check | `feature_store/`, `src/features/skew_check.py` |
| Orchestration | `airflow/dags/traffic_pipeline.py` |
| Kubeflow pipeline | `kubeflow/` |
| Drift monitoring | `src/monitoring/monitor.py`, `drift_exporter.py` |
| Flask API | `deployment/flask_api/` (`/health`, `/model-info`, `/predict`, `/metrics`) |
| BentoML | `deployment/bento/` |
| Docker, Prometheus, Grafana | `deployment/docker/`, `deployment/monitoring/` |
| Kubernetes | `deployment/kubernetes/`, `scripts/k8s_*.sh` |
| AWS deployment and rollback | `.github/workflows/deploy.yml`, `deployment/aws/` |
| Tests and CI | `tests/`, `.github/workflows/ci.yaml` |
| Security scans | `scripts/scan_security.sh` |

## Quick start

```bash
pip install -r requirements.txt dvc-s3 flask prometheus-client bentoml==1.4.40
python -m pytest tests/ -q
```

Reproducing the pipeline needs the raw data from DagsHub and a running MLflow server. See the runbook. Never run `dvc repro` on the machine that holds the deployed model without checking the model version first, because it retrains and overwrites `artifacts/random_forest.joblib`.

## Team

Minahil: data, ML code, experiment tracking, feature store, Airflow, tests, original CI.
Urwa: serving, Docker, AWS, Kubernetes, monitoring, security, and the pipeline additions (validation, quality gate, tuning, registry, DVC pipeline, Kubeflow). Exact contributions are in the report.
