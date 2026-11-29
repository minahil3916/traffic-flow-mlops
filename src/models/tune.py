"""Compare hyperparameter candidates on the validation set and log them to MLflow."""
import os
import time

import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.config import load_config
from src.models.random_forest import evaluate_model, prepare_training_data


def main():
    config = load_config()
    tuning = load_config("model_params")["tuning"]
    paths = config["paths"]
    sequences = np.load(paths["sequences"])
    train = np.load(paths["splits"])["train"]
    mean, std = train[:, :, 0].mean(), train[:, :, 0].std()
    X, y = prepare_training_data(
        sequences["X_train"], sequences["y_train"], tuning["sample_size"]
    )

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(config["mlflow"]["experiment"])
    results = []
    with mlflow.start_run(run_name="tuning"):
        for number, params in enumerate(tuning["candidates"], 1):
            with mlflow.start_run(run_name=f"candidate-{number}", nested=True):
                started = time.time()
                model = RandomForestRegressor(random_state=42, n_jobs=-1, **params)
                model.fit(X, y)
                duration = time.time() - started
                # The test set is not used here, so it stays unseen for the quality gate
                mae, rmse = evaluate_model(
                    model, sequences["X_val"], sequences["y_val"], mean, std
                )
                metrics = {
                    "validation_mae": mae,
                    "validation_rmse": rmse,
                    "training_seconds": duration,
                }
                mlflow.log_params({**params, "sample_size": tuning["sample_size"]})
                mlflow.log_metrics(metrics)
                results.append({**params, **metrics})
                print(f"candidate {number}: {params} validation MAE {mae:.4f}")
        table = pd.DataFrame(results).sort_values("validation_mae")
        table.to_csv("reports/tuning_results.csv", index=False)
        mlflow.log_artifact("reports/tuning_results.csv")
    print("\nBest candidate:\n", table.iloc[0].to_string())


if __name__ == "__main__":
    main()
