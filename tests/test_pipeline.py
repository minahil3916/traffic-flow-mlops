import ast
import json

import numpy as np
from prometheus_client import CollectorRegistry, generate_latest

from src.config import ROOT, load_config
from src.monitoring.decision import SKIP, TRAIN, choose_branch
from src.monitoring.drift_exporter import DriftCollector
from src.monitoring.monitor import simulate_drift, summarize, to_frame


def write_status(path, detected):
    path.write_text(json.dumps({
        "drift_detected": detected, "drift_share": 1.0 if detected else 0.0,
        "missing_share": 0.0, "columns": {"flow": {"score": 0.4, "drifted": detected}},
    }))
    return path


def test_branching(tmp_path):
    quiet = write_status(tmp_path / "quiet.json", False)
    drifted = write_status(tmp_path / "drifted.json", True)
    assert choose_branch(quiet) == SKIP
    assert choose_branch(drifted) == TRAIN
    assert choose_branch(quiet, force=True) == TRAIN


def test_simulated_drift_changes_only_a_copy():
    frame = to_frame(np.ones((10, 4, 3)), sample_size=20)
    assert simulate_drift(frame)["flow"].mean() == 1.5
    assert frame["flow"].mean() == 1.0


def test_summarize():
    def column(name, score):
        return {"config": {"type": "evidently:metric_v2:ValueDrift", "column": name,
                           "method": "Wasserstein distance (normed)", "threshold": 0.1},
                "value": score}
    report = {"metrics": [
        {"config": {"type": "evidently:metric_v2:DriftedColumnsCount"},
         "value": {"count": 1.0, "share": 0.5}},
        column("flow", 0.3), column("speed", 0.01),
    ]}
    status = summarize(report, share_threshold=0.5)
    assert status["drift_detected"]
    assert status["columns"]["flow"]["drifted"]
    assert not status["columns"]["speed"]["drifted"]
    assert not summarize(report, share_threshold=0.6)["drift_detected"]


def test_exporter(tmp_path):
    for path, expected in [
        (write_status(tmp_path / "s.json", True), "traffic_data_drift_detected 1.0"),
        (tmp_path / "missing.json", "traffic_data_drift_status_available 0.0"),
    ]:
        registry = CollectorRegistry()
        registry.register(DriftCollector(path))
        assert expected in generate_latest(registry).decode()


def test_dag_parses_and_candidate_does_not_replace_deployed_model():
    source = (ROOT / "airflow" / "dags" / "traffic_pipeline.py").read_text()
    ast.parse(source)
    assert load_config()["paths"]["model"] not in source


def test_candidate_paths_can_be_overridden(monkeypatch):
    monkeypatch.setenv("PIPELINE_MODEL_PATH", "artifacts/candidate/model.joblib")
    assert load_config()["paths"]["model"] == "artifacts/candidate/model.joblib"
