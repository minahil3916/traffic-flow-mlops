"""A fixed small dataset must keep giving a model that beats the persistence baseline."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from src.config import load_config
from src.models.evaluate import check_gate


def make_sequences(seed=0, sensors=6, steps=1500):
    rng = np.random.default_rng(seed)
    t = np.arange(steps)
    flow = 200 + 100 * np.sin(2 * np.pi * t / 288)[:, None] + rng.normal(0, 10, (steps, sensors))
    flow = (flow - flow.mean()) / flow.std()
    X, y = [], []
    for i in range(12, steps - 3):
        X.append(flow[i - 12:i].T.reshape(-1))
        y.append(flow[i + 2])
    return np.array(X), np.array(y)


def test_model_beats_persistence_and_is_reproducible():
    X, y = make_sequences()
    split = 1000
    results = []
    for _ in range(2):
        model = RandomForestRegressor(n_estimators=20, max_depth=10, random_state=42, n_jobs=1)
        model.fit(X[:split], y[:split])
        results.append(model.predict(X[split:]))
    assert np.allclose(results[0], results[1]), "training must be reproducible"
    mae = np.abs(results[0] - y[split:]).mean()
    persistence = np.abs(X[split:, 11::12] - y[split:]).mean()
    assert mae < persistence


def test_gate_thresholds_have_not_been_loosened():
    rules = load_config()["quality_gate"]
    assert rules["max_test_mae"] <= 23.5
    assert rules["max_regression_pct"] <= 2.0
    assert not all(check_gate(30.0, 25.47, rules).values())
