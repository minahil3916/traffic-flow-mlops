"""Retraining decision used by the Airflow DAG (standard library only)."""
import json
from pathlib import Path

TRAIN = "train_candidate"
SKIP = "skip_retraining"


def choose_branch(status_path, force=False):
    """Retrain when drift was detected or when retraining is forced."""
    if force:
        return TRAIN
    status = json.loads(Path(status_path).read_text())
    return TRAIN if status["drift_detected"] else SKIP
