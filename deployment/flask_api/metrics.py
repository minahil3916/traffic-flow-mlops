"""Prometheus metrics for the API. Assumes a single server process."""
import time

from flask import Response, g, request
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

REQUESTS = Counter(
    "traffic_api_requests_total", "HTTP requests", ["method", "endpoint", "status"]
)
LATENCY = Histogram(
    "traffic_api_request_duration_seconds", "Request duration", ["endpoint"]
)
PREDICTIONS = Counter("traffic_api_predictions_total", "Predictions served", ["model_version"])
DATA_QUALITY_FAILURES = Counter(
    "traffic_api_data_quality_failures_total", "Prediction requests rejected by validation"
)
CONGESTED_SENSORS = Gauge(
    "traffic_api_congested_sensors", "Sensors above capacity in the latest prediction"
)
MODEL_LOADED = Gauge("traffic_api_model_loaded", "1 if the model is loaded, else 0")


def init_metrics(app, model):
    MODEL_LOADED.set(0 if model is None else 1)

    @app.before_request
    def start_timer():
        g.start = time.perf_counter()

    @app.after_request
    def record(response):
        # Use the route pattern, so unknown URLs cannot create endless label values
        endpoint = request.url_rule.rule if request.url_rule else "unmatched"
        if endpoint != "/metrics":
            REQUESTS.labels(request.method, endpoint, str(response.status_code)).inc()
            if "start" in g:
                LATENCY.labels(endpoint).observe(time.perf_counter() - g.start)
        return response

    @app.get("/metrics")
    def metrics_endpoint():
        return Response(generate_latest(), content_type=CONTENT_TYPE_LATEST)
