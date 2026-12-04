# Project Report: Traffic Flow Forecasting and Congestion Prediction

## 1. Problem
Predict traffic flow 15 minutes ahead for 307 sensors and alert when predicted flow exceeds a capacity threshold (500 vehicles per interval in the demo; this is provisional and configurable through `CAPACITY_THRESHOLD`).

## 2. Architecture
See the diagram in the README. Data is versioned with DVC (remote on DagsHub). Airflow runs validation, preprocessing and a drift check daily. A drift detection, or a manual force, triggers retraining either locally or as a Kubeflow pipeline. A candidate model is deployed only if it passes the quality gate. The approved model is stored in S3 and served by a Flask API in a Docker image on EC2, with Prometheus and Grafana for monitoring and CloudWatch for logs and alarms.

## 3. Interface contract
| Item | Value |
|---|---|
| Input | array shaped (12, 307, 3): flow, occupancy, speed |
| Output | flow per sensor, 15 minutes ahead |
| Registered model | `traffic-flow-rf`, alias `approved` |
| Gate metric | test MAE |
| Thresholds | MAE at most 23.5; at least 5 percent better than persistence; at most 2 percent worse than the deployed model (22.0746) |
| S3 layout | `s3://traffic-flow-mlops-urwa/models/random_forest/<version>/` with model, statistics and `quality_gate.json` |
| Configuration | `configs/*.yaml` |
| Airflow to Kubeflow | KFP client in `kubeflow/run_pipeline.py`; parameters `sample_size`, `n_estimators`; returns run ID and final state |

## 4. Results
Test MAE 22.07 and RMSE 34.70 against 25.47 and 40.15 for persistence. The validation-set comparison of four hyperparameter candidates is in `reports/tuning_results.csv`.

## 5. Evidence of automation
| Demonstration | Result |
|---|---|
| Airflow, no drift | retraining skipped |
| Airflow, simulated drift | candidate trained, passed the gate, registered |
| Airflow, forced weak model (100 samples) | quality gate failed, registration blocked |
| Kubernetes, pod deleted under load | 150 of 150 requests succeeded |
| Kubernetes, process crash | container restarted automatically |
| Drift alert | `DataDriftDetected` firing in Prometheus |
| Kubeflow | [ADD after running: run IDs and screenshots for a passed and a rejected run] |
| Rollback | [ADD after running the rollback demo] |

## 6. Risk assessment
| Risk | Impact | Mitigation |
|---|---|---|
| Data drift (new roads, seasons, incidents) | Forecasts degrade silently | Evidently check on every run, `DataDriftDetected` alert, retraining pipeline |
| A worse model reaches production | Wrong alerts and decisions | Quality gate, registry alias, deploy refuses a model without a passing gate report, automatic rollback |
| Model or data tampering | Wrong or unsafe predictions | Checksum of the model in the deploy workflow, S3 access limited to the deploy role, immutable ECR tags |
| Leaked credentials | Account abuse and cost | GitHub OIDC instead of access keys, no secrets in the repository, `.env` ignored, tokens only in local config |
| Single server | Downtime | Health check and automatic restart, rollback, Kubernetes replicas shown locally |
| Cost overrun | Credit used up | Budget alerts at 50 and 80 percent, small instance, stop when idle, cleanup list in the runbook |
| Unreliable sensor data | Bad training data | Pandera validation stops the pipeline before training |

## 7. Dataset licensing and bias
PEMS04 originates from the Caltrans Performance Measurement System (PeMS) in California and is redistributed in benchmark collections. The licence and terms of use of the redistributed file were not verified for this report; before sharing the dataset publicly, check the PeMS terms at pems.dot.ca.gov. The raw data is kept in DVC storage and not committed to Git.
Bias and limits: one region (Bay Area, District 4) and about two months, so seasonal patterns, holidays and different road types are not covered. PEMS04 has no timestamps, so a synthetic 5-minute timeline is used, and time-of-day features are therefore not real. Sensors with missing or zero readings may be under-represented in evaluation. The model should not be used for other regions without retraining.

## 8. Security
| Control | Where |
|---|---|
| No credentials in Git | `.gitignore`, OIDC role for GitHub Actions |
| Least privilege IAM | deploy role limited to one ECR repository, model objects and one instance |
| Server access | security group allows port 8000 from one IP only; management through SSM, no SSH |
| Container hardening | non-root user, health check, pinned dependencies, resource limits in Kubernetes |
| Input validation | Flask API rejects malformed, oversized or wrong-type requests |
| Dependency scan | `pip-audit` in CI |
| Image scan | `scripts/scan_security.sh` using Trivy 0.69.3 (versions 0.69.4 to 0.69.6 were compromised in March 2026) |
| Lint | Ruff in CI |

## 9. Cost
| Resource | Notes |
|---|---|
| EC2 t3.small | main cost while running; stopped when idle |
| EBS volume | billed while the instance is stopped, at about $0.08 per GB-month for gp3 |
| S3, ECR, CloudWatch | small, model about 59 MB; logs kept 1 week |
| Controls | budget alerts at 50 and 80 percent, AWS credit, cleanup after evaluation |
Everything else (Codespaces, DagsHub, GitHub Actions, kind, Kubeflow, Airflow, Prometheus, Grafana) runs on free tiers or locally.

## 10. Limitations
- The team has two members although the specification asks for three.
- The Kubeflow run used a local kind cluster, not a managed cluster.
- Model data in DVC: processed files and the model were not pushed to the DagsHub DVC remote; they are rebuilt with `dvc repro`.
- The capacity threshold is a placeholder, not an engineering value.

## 11. Individual contribution statements
**Minahil:** [ADD, in her own words] data acquisition and EDA, preprocessing, Random Forest training, MLflow tracking, Feast feature definitions, Evidently drift detection, first Airflow DAG, tests, initial CI.

**Urwa:** Flask API and tests, Docker, Docker Compose, Prometheus and Grafana, BentoML, AWS (S3, ECR, EC2, IAM, OIDC, CloudWatch, budget), deploy workflow with rollback, Kubernetes manifests and failure demonstrations, data validation, quality gate, tuning, model registry, DVC pipeline, Airflow retraining pipeline, drift monitor and exporter, Kubeflow pipeline, Feast skew check, regression tests, Ruff and security scans. Some of the data and pipeline items belong to Minahil's area in the work division and were taken over because they were missing from the repository.
