"""Publish the latest drift check to Prometheus (port 8001)."""
import json
import os
import time
from pathlib import Path

from prometheus_client import REGISTRY, start_http_server
from prometheus_client.core import GaugeMetricFamily

STATUS_FILE = Path(os.getenv("DRIFT_STATUS", "reports/drift/drift_status.json"))


class DriftCollector:
    """Reads the status file on every scrape."""

    def __init__(self, path=STATUS_FILE):
        self.path = Path(path)

    def collect(self):
        try:
            status = json.loads(self.path.read_text())
        except (OSError, ValueError):
            yield GaugeMetricFamily("traffic_data_drift_status_available", "Status file readable", 0)
            return
        yield GaugeMetricFamily("traffic_data_drift_status_available", "Status file readable", 1)
        yield GaugeMetricFamily(
            "traffic_data_drift_detected", "1 if drift was detected", float(status["drift_detected"])
        )
        yield GaugeMetricFamily(
            "traffic_data_drift_share", "Share of drifted columns", status["drift_share"]
        )
        yield GaugeMetricFamily(
            "traffic_data_missing_share", "Share of missing values", status["missing_share"]
        )
        scores = GaugeMetricFamily(
            "traffic_data_drift_score", "Drift score per column", labels=["column"]
        )
        for column, values in status["columns"].items():
            scores.add_metric([column], values["score"])
        yield scores


if __name__ == "__main__":
    REGISTRY.register(DriftCollector())
    start_http_server(8001)
    print(f"Serving drift metrics from {STATUS_FILE} on :8001", flush=True)
    while True:
        time.sleep(60)
