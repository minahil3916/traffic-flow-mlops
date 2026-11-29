"""Quality gate: decide whether a trained model may be deployed."""
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np

from src.config import load_config
from src.models.baseline_model import evaluate_baseline
from src.models.random_forest import evaluate_model


def check_gate(candidate_mae, persistence_mae, rules):
    """Return each rule with True (passed) or False (failed)."""
    improvement = 100 * (persistence_mae - candidate_mae) / persistence_mae
    allowed = rules["deployed_test_mae"] * (1 + rules["max_regression_pct"] / 100)
    return {
        "below_max_mae": bool(candidate_mae <= rules["max_test_mae"]),
        "beats_persistence": bool(
            improvement >= rules["min_improvement_over_persistence_pct"]
        ),
        "no_regression_vs_deployed": bool(candidate_mae <= allowed),
    }


def model_version(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def main():
    config = load_config()
    paths = config["paths"]
    sequences = np.load(paths["sequences"])
    train = np.load(paths["splits"])["train"]
    mean, std = train[:, :, 0].mean(), train[:, :, 0].std()
    X, y = sequences["X_test"], sequences["y_test"]

    mae, rmse = evaluate_model(joblib.load(paths["model"]), X, y, mean, std)
    persistence_mae, _ = evaluate_baseline(X, y, mean, std)
    checks = check_gate(mae, persistence_mae, config["quality_gate"])
    report = {
        "model_version": model_version(paths["model"]),
        "test_mae": float(mae),
        "test_rmse": float(rmse),
        "persistence_test_mae": float(persistence_mae),
        "checks": checks,
        "passed": all(checks.values()),
    }
    Path(paths["gate_report"]).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        sys.exit("Quality gate FAILED: this model must not be deployed")


if __name__ == "__main__":
    main()
