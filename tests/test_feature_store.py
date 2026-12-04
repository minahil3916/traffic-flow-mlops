import shutil
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("feast")
from feast import FeatureStore  # noqa: E402

from src.config import ROOT  # noqa: E402
from src.features.skew_check import compare_stores  # noqa: E402


@pytest.fixture
def store(tmp_path):
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    for name in ("feature_definitions.py", "feature_store.yaml"):
        shutil.copy(ROOT / "feature_store" / name, repo / name)
    stamps = pd.date_range("2026-01-01", periods=6, freq="5min")
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({
        "event_timestamp": np.repeat(stamps, 3),
        "sensor_id": np.tile(np.arange(3), 6),
        "flow": rng.uniform(0, 500, 18).astype(np.float32),
        "occupancy": rng.uniform(0, 1, 18).astype(np.float32),
        "speed": rng.uniform(30, 70, 18).astype(np.float32),
    })
    frame.to_parquet(repo / "data" / "traffic_features.parquet", index=False)
    feature_store = FeatureStore(repo_path=str(repo))
    return feature_store, repo, stamps


def apply_definitions(repo):
    import importlib.util

    spec = importlib.util.spec_from_file_location("defs", repo / "feature_definitions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_online_matches_offline(store):
    feature_store, repo, stamps = store
    defs = apply_definitions(repo)
    feature_store.apply([defs.sensor, defs.traffic_features])
    feature_store.materialize(
        start_date=stamps[0].to_pydatetime(),
        end_date=(stamps[-1] + timedelta(minutes=5)).to_pydatetime(),
    )
    result = compare_stores(feature_store, [0, 1, 2])
    assert result["passed"], result
