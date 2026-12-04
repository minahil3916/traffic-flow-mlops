"""Kubeflow pipeline: validate, preprocess, train, quality gate, publish or reject.

Compile with:  python kubeflow/pipeline.py
"""
from pathlib import Path

from kfp import compiler, dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output

IMAGE = "traffic-ml:v1"   # built from kubeflow/Dockerfile.ml


def component(function):
    """Every step runs in the project image, which already contains kfp."""
    return dsl.component(base_image=IMAGE, install_kfp_package=False)(function)


@component
def validate_data() -> int:
    import os
    import sys

    app = os.getenv("APP_DIR", "/app")
    os.chdir(app)
    sys.path.insert(0, app)
    import numpy as np

    from src.config import load_config
    from src.data.validation import validate_array

    config = load_config()
    rows = validate_array(np.load(config["paths"]["raw_data"])["data"], config["validation"])
    print(f"Data validation passed: {rows:,} readings")
    return rows


@component
def preprocess(rows: int, splits: Output[Dataset], sequences: Output[Dataset]):
    import os
    import runpy
    import shutil
    import sys

    app = os.getenv("APP_DIR", "/app")
    os.chdir(app)
    sys.path.insert(0, app)
    print(f"Preprocessing {rows:,} validated readings")
    for script in ("split_data", "normalize_data", "create_sequences"):
        runpy.run_path(f"src/data/{script}.py", run_name="__main__")
    shutil.copy("data/processed/traffic_splits.npz", splits.path)
    shutil.copy("data/processed/traffic_sequences.npz", sequences.path)


@component
def train_model(
    sequences: Input[Dataset], model: Output[Model], sample_size: int, n_estimators: int
):
    import os
    import sys

    app = os.getenv("APP_DIR", "/app")
    os.chdir(app)
    sys.path.insert(0, app)
    import joblib
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    from src.models.random_forest import prepare_training_data

    data = np.load(sequences.path)
    X, y = prepare_training_data(data["X_train"], data["y_train"], sample_size)
    forest = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=15, min_samples_leaf=5,
        random_state=42, n_jobs=-1,
    )
    forest.fit(X, y)
    joblib.dump(forest, model.path)
    model.metadata.update(sample_size=sample_size, n_estimators=n_estimators)
    print(f"Trained on {len(X):,} examples")


@component
def quality_gate(
    splits: Input[Dataset], sequences: Input[Dataset], model: Input[Model],
    metrics: Output[Metrics],
) -> bool:
    import os
    import sys

    app = os.getenv("APP_DIR", "/app")
    os.chdir(app)
    sys.path.insert(0, app)
    import joblib
    import numpy as np

    from src.config import load_config
    from src.models.baseline_model import evaluate_baseline
    from src.models.evaluate import check_gate
    from src.models.random_forest import evaluate_model

    data = np.load(sequences.path)
    train = np.load(splits.path)["train"]
    mean, std = train[:, :, 0].mean(), train[:, :, 0].std()
    X, y = data["X_test"], data["y_test"]
    mae, rmse = evaluate_model(joblib.load(model.path), X, y, mean, std)
    baseline_mae, _ = evaluate_baseline(X, y, mean, std)
    checks = check_gate(mae, baseline_mae, load_config()["quality_gate"])
    for name, value in [("test_mae", mae), ("test_rmse", rmse), ("persistence_mae", baseline_mae)]:
        metrics.log_metric(name, float(value))
    print(f"test MAE {mae:.4f}, persistence MAE {baseline_mae:.4f}, checks {checks}")
    return all(checks.values())


@component
def publish_model(model: Input[Model], approved: Output[Model]):
    """Runs only for a model that passed the gate."""
    import hashlib
    import shutil

    shutil.copy(model.path, approved.path)
    with open(approved.path, "rb") as handle:
        version = hashlib.sha256(handle.read()).hexdigest()[:12]
    approved.metadata.update(status="approved", model_version=version)
    print(f"Published approved model {version}")


@component
def reject_model():
    print("Quality gate failed: the model was NOT published")


@dsl.pipeline(name="traffic-flow-training")
def traffic_pipeline(sample_size: int = 150000, n_estimators: int = 100):
    validated = validate_data()
    prepared = preprocess(rows=validated.output)
    trained = train_model(
        sequences=prepared.outputs["sequences"],
        sample_size=sample_size, n_estimators=n_estimators,
    )
    trained.set_retry(num_retries=2, backoff_duration="30s")
    gate = quality_gate(
        splits=prepared.outputs["splits"],
        sequences=prepared.outputs["sequences"],
        model=trained.outputs["model"],
    )
    with dsl.If(gate.outputs["Output"] == True, name="gate-passed"):  # noqa: E712
        publish_model(model=trained.outputs["model"])
    with dsl.Else(name="gate-failed"):
        reject_model()


if __name__ == "__main__":
    target = str(Path(__file__).with_name("traffic_pipeline.yaml"))
    compiler.Compiler().compile(traffic_pipeline, target)
    print(f"Compiled to {target}")
