# Traffic Flow Forecasting and Congestion Prediction – MLOps

An end-to-end MLOps project for traffic flow forecasting and congestion prediction using the **PEMS04 traffic dataset**.

## 1. Project Overview

This project aims to develop a machine learning pipeline that predicts traffic flow using historical traffic measurements and applies MLOps practices to automate data processing, model training, experiment tracking, feature management, and data drift monitoring.

The project follows an end-to-end machine learning lifecycle, from dataset acquisition to model evaluation and pipeline orchestration.

## 2. Dataset

**Dataset:** PEMS04

- 307 traffic sensors
- 16,992 time steps
- 5-minute sampling intervals
- 3 features: Flow, Occupancy, and Speed
- Approximately 59 days of traffic observations

The dataset is stored and versioned using DVC, with DagsHub configured as the remote storage.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Experiment Tracking | MLflow |
| Data Version Control | DVC |
| Remote Data Storage | DagsHub |
| Feature Store | Feast |
| Workflow Orchestration | Apache Airflow |
| Drift Monitoring | Evidently AI |
| Automated Testing | Pytest |
| CI/CD | GitHub Actions |

## 4. Project Pipeline

The current pipeline consists of the following stages:

1. **Data Acquisition and Validation:** Download and inspect the PEMS04 dataset.
2. **Exploratory Data Analysis:** Analyze traffic distributions, sensor-level patterns, temporal dependencies, and feature correlations.
3. **Preprocessing:** Split data chronologically into training, validation, and testing sets.
4. **Normalization:** Calculate normalization statistics from training data and apply them to all splits.
5. **Sequence Generation:** Generate historical input sequences for traffic flow forecasting.
6. **Model Training:** Train and evaluate a Random Forest regression model.
7. **Experiment Tracking:** Record model parameters, metrics, and artifacts using MLflow.
8. **Feature Management:** Use Feast to register and retrieve traffic features.
9. **Drift Monitoring:** Compare training and testing data distributions using Evidently AI.
10. **Workflow Orchestration:** Automate preprocessing, training, and drift detection using Apache Airflow.
11. **Automated Testing:** Validate preprocessing and model functionality using Pytest.
12. **Continuous Integration:** Run automated tests through GitHub Actions.

## 5. Model Results

The Random Forest model is evaluated against a persistence baseline.

| Model | Validation MAE | Test MAE | Test RMSE |
|---|---:|---:|---:|
| Persistence Baseline | 24.58 | 25.47 | 40.15 |
| Random Forest | 21.27 | 22.07 | 34.70 |

The Random Forest model improves test MAE by approximately 13.3% compared with the persistence baseline.

## 6. Data Drift Monitoring

Evidently AI is used to compare the training and testing data distributions.

Two experiments are included:

- Actual dataset comparison to assess distribution changes.
- Artificial drift experiment to verify that the monitoring system detects deliberately introduced changes.

The generated HTML reports are saved in the `reports/` directory.

## 7. Automated Testing and CI

Pytest is used to test:

- Training sequence generation.
- Evaluation sequence generation.
- Sequence target correctness.
- Model training data preparation.
- Random Forest predictions.
- Model evaluation metrics.

GitHub Actions automatically executes the test suite on pushes to the `main` branch and pull requests targeting `main`.

## 8. Repository Structure

```text
traffic-flow-mlops/
│
├── airflow/
│   └── dags/
├── configs/
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── feature_store/
├── kubeflow/
├── notebooks/
├── reports/
│   └── figures/
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── pipelines/
│   └── monitoring/
├── tests/
├── artifacts/
├── deployment/
│   ├── docker/
│   └── kubernetes/
├── .github/
│   └── workflows/
├── .dvc/
├── .dvcignore
├── .gitignore
└── README.md
```

## 9. Running the Tests

Install the required dependencies in your Python environment, then execute:

```bash
python -m pytest tests/ -v
```

## 10. Experiment Tracking

Start the MLflow tracking server:

```bash
mlflow server --host 127.0.0.1 --port 5000
```

Open the MLflow dashboard:

http://127.0.0.1:5000

## 11. Workflow Orchestration

The Airflow DAG is named:

`traffic_flow_ml_pipeline`

It orchestrates preprocessing, sequence generation, model training, and data drift detection.

The Airflow dashboard can be accessed locally at:

http://localhost:8080

## 12. Team

**Project:** Traffic Flow Forecasting and Congestion Prediction using MLOps

This project is developed collaboratively, with responsibilities divided across machine learning, MLOps infrastructure, deployment, and monitoring.

---

*This README describes the implemented project components. Additional deployment and integration components will be documented as they are completed.*