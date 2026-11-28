"""Register the trained model in the BentoML model store as a new version."""
import shutil
from pathlib import Path

import bentoml

from deployment.flask_api.model_loader import ROOT, load_model

MODEL_NAME = "traffic_rf"


def save(model_path=ROOT / "artifacts/random_forest.joblib"):
    loaded = load_model()
    metadata = {
        "model_version": loaded.version,
        "mean": loaded.mean.tolist(),
        "std": loaded.std.tolist(),
    }
    with bentoml.models.create(MODEL_NAME, metadata=metadata) as stored:
        shutil.copy(Path(model_path), Path(stored.path) / "model.joblib")
    return stored.tag


if __name__ == "__main__":
    print("Saved", save())
