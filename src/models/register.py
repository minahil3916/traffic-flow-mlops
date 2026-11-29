"""Log the evaluated model to MLflow and add it to the Model Registry."""
import json
import os
import subprocess
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import yaml

from src.config import load_config
from src.models.evaluate import model_version


def main():
    config = load_config()
    paths, settings = config["paths"], config["mlflow"]
    report = json.loads(Path(paths["gate_report"]).read_text())
    if report["model_version"] != model_version(paths["model"]):
        sys.exit("The gate report belongs to a different model: run evaluate first")
    if not report["passed"]:
        sys.exit("Quality gate failed: the model will not be registered")

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    data_hash = yaml.safe_load(Path(paths["raw_data"] + ".dvc").read_text())["outs"][0]["md5"]
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(settings["experiment"])
    model = joblib.load(paths["model"])
    with mlflow.start_run(run_name="register"):
        mlflow.set_tags(
            {"git_commit": commit, "dvc_data_md5": data_hash,
             "model_version": report["model_version"]}
        )
        mlflow.log_params(model.get_params())
        mlflow.log_metrics(
            {k: report[k] for k in ("test_mae", "test_rmse", "persistence_test_mae")}
        )
        mlflow.log_artifact(paths["gate_report"])
        info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name=settings["registered_model"],
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
    version = info.registered_model_version
    client = mlflow.MlflowClient()
    try:
        client.set_registered_model_alias(settings["registered_model"], "approved", version)
        print(f"Registered version {version} with alias 'approved'")
    except mlflow.MlflowException:
        # Some hosted registries do not support aliases
        client.set_model_version_tag(settings["registered_model"], version, "status", "approved")
        print(f"Registered version {version} with tag status=approved")


if __name__ == "__main__":
    main()
