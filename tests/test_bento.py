"""Integration test: stored model -> BentoML service -> HTTP prediction."""
import os
import subprocess
import sys

import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor

pytest.importorskip("bentoml")

SCRIPT = """
import numpy as np
from starlette.testclient import TestClient
from deployment.bento.save_model import save
save(model_path=__import__("os").environ["MODEL_PATH"])
from deployment.bento.service import TrafficService
with TestClient(TrafficService.to_asgi()) as client:
    assert client.get("/healthz").status_code == 200
    good = client.post("/predict", json={"sequence": np.ones((12, 307, 3)).tolist()})
    assert good.status_code == 200, good.text
    assert len(good.json()["predictions"]) == 307
    assert client.post("/predict", json={"sequence": [1]}).status_code == 400
    assert client.post("/model-info", json={}).json()["model_version"]
"""


def test_bento_service(tmp_path):
    model = RandomForestRegressor(n_estimators=2, max_depth=2, random_state=42)
    model.fit(np.random.rand(50, 36), np.random.rand(50))
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    # A temporary BentoML home keeps the test away from the real model store
    env = {**os.environ, "BENTOML_HOME": str(tmp_path / "home"), "MODEL_PATH": str(path)}
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr[-3000:]
