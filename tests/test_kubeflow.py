import yaml

from src.config import ROOT


def test_compiled_pipeline_has_every_step_and_a_gate():
    text = (ROOT / "kubeflow" / "traffic_pipeline.yaml").read_text()
    spec = next(yaml.safe_load_all(text))
    names = " ".join(spec["components"])
    for step in ("validate-data", "preprocess", "train-model", "quality-gate",
                 "publish-model", "reject-model"):
        assert step in names
    conditions = [
        task
        for part in spec["components"].values()
        for task in part.get("dag", {}).get("tasks", {}).values()
        if "triggerPolicy" in task
    ]
    assert len(conditions) == 2, "publish and reject must both depend on the gate"
