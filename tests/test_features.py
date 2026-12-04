import numpy as np
import pandas as pd

from feature_store.prepare_features import prepare_features


def test_prepared_features_match_raw_data(tmp_path, monkeypatch):
    raw = np.random.default_rng(0).uniform(0, 100, (6, 4, 3))
    (tmp_path / "data" / "raw").mkdir(parents=True)
    np.savez(tmp_path / "data" / "raw" / "pems04.npz", data=raw)
    monkeypatch.chdir(tmp_path)
    prepare_features()
    frame = pd.read_parquet(tmp_path / "feature_store" / "data" / "traffic_features.parquet")
    assert len(frame) == 6 * 4
    assert set(frame.columns) == {"event_timestamp", "sensor_id", "flow", "occupancy", "speed"}
    assert frame["event_timestamp"].is_monotonic_increasing
    first = frame[(frame.sensor_id == 2)].iloc[3]
    assert np.isclose(first["flow"], raw[3, 2, 0], atol=1e-3)
