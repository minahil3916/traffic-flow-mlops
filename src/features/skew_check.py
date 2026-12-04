"""Training-serving skew check: offline (training) and online (serving) features must match.

    cd feature_store && feast apply && cd ..
    python -m src.features.skew_check
"""
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd
from feast import FeatureStore

FEATURES = ["traffic_features:flow", "traffic_features:occupancy", "traffic_features:speed"]
COLUMNS = ["flow", "occupancy", "speed"]


def compare_stores(store, sensor_ids, tolerance=1e-4):
    """Return the largest difference between offline and online values for each feature."""
    data = pd.read_parquet(Path(store.repo_path) / "data" / "traffic_features.parquet")
    latest = data["event_timestamp"].max()
    entity_df = pd.DataFrame(
        {"sensor_id": list(sensor_ids), "event_timestamp": [latest] * len(sensor_ids)}
    )
    offline = store.get_historical_features(entity_df=entity_df, features=FEATURES).to_df()
    online = store.get_online_features(
        features=FEATURES, entity_rows=[{"sensor_id": s} for s in sensor_ids]
    ).to_df()
    offline = offline.sort_values("sensor_id").reset_index(drop=True)
    online = online.sort_values("sensor_id").reset_index(drop=True)
    differences = {c: float((offline[c] - online[c]).abs().max()) for c in COLUMNS}
    return {"differences": differences, "passed": all(d <= tolerance for d in differences.values())}


def main():
    store = FeatureStore(repo_path="feature_store")
    data = pd.read_parquet("feature_store/data/traffic_features.parquet", columns=["event_timestamp"])
    end = data["event_timestamp"].max().to_pydatetime()
    store.materialize(start_date=end - timedelta(hours=2), end_date=end + timedelta(minutes=5))
    result = compare_stores(store, range(10))
    print(result)
    if not result["passed"]:
        sys.exit("Training-serving skew detected")
    print("No training-serving skew")


if __name__ == "__main__":
    main()
