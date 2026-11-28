"""Load the trained model and the training normalization statistics."""
import hashlib
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ["Flow", "Occupancy", "Speed"]
LOOKBACK, SENSORS = 12, 307


class TrafficModel:
    def __init__(self, model, mean, std, version="unknown"):
        self.model = model
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        self.version = version

    def predict(self, sequence):
        """Raw (12, 307, 3) readings -> flow per sensor, 15 minutes ahead."""
        scaled = ((sequence - self.mean) / self.std).astype(np.float32)
        # Same layout as training: one row of 36 values per sensor
        rows = scaled.transpose(1, 0, 2).reshape(SENSORS, LOOKBACK * len(FEATURES))
        return self.model.predict(rows) * self.std[0] + self.mean[0]


def file_version(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def load_model():
    model_path = Path(os.getenv("MODEL_PATH", ROOT / "artifacts/random_forest.joblib"))
    stats_path = Path(os.getenv("STATS_PATH", ROOT / "reports/normalization_statistics.csv"))
    stats = pd.read_csv(stats_path).set_index("Feature").loc[FEATURES]
    # joblib files can run code when loaded: only load models trained by this project
    return TrafficModel(
        joblib.load(model_path),
        stats["Training_Mean"].to_numpy(),
        stats["Training_Std"].to_numpy(),
        os.getenv("MODEL_VERSION") or file_version(model_path),
    )
