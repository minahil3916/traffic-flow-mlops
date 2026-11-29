from src.config import load_config
from src.models.evaluate import check_gate

RULES = load_config()["quality_gate"]


def test_current_model_passes():
    assert all(check_gate(22.07, 25.47, RULES).values())


def test_worse_than_deployed_fails():
    assert not check_gate(23.0, 25.47, RULES)["no_regression_vs_deployed"]


def test_weak_model_fails_every_rule():
    assert not any(check_gate(26.0, 25.47, RULES).values())
