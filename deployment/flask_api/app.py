"""Flask REST API for traffic flow forecasting and congestion alerts."""
import logging
import os

import numpy as np
from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

from deployment.flask_api import metrics
from deployment.flask_api.model_loader import FEATURES, LOOKBACK, SENSORS, load_model

EXPECTED_SHAPE = (LOOKBACK, SENSORS, len(FEATURES))
logger = logging.getLogger("traffic_api")


def parse_sequence(payload):
    """Validate the request body. Raises ValueError with a readable message."""
    if not isinstance(payload, dict) or "sequence" not in payload:
        raise ValueError("Body must be a JSON object with a 'sequence' field")
    try:
        array = np.asarray(payload["sequence"])
    except ValueError:
        raise ValueError("'sequence' has rows of unequal length") from None
    if array.shape != EXPECTED_SHAPE:
        raise ValueError(f"'sequence' must have shape {EXPECTED_SHAPE}, got {array.shape}")
    if array.dtype.kind not in "iuf":
        raise ValueError("'sequence' must contain only numbers")
    if not np.isfinite(array).all() or (array < 0).any():
        raise ValueError("'sequence' values must be finite and non-negative")
    return array.astype(np.float64)


def create_app(model=None, threshold=None):
    logging.basicConfig(level=logging.INFO)
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
    # Provisional value (vehicles per 5 minutes): agree the real one with the team
    if threshold is None:
        threshold = float(os.getenv("CAPACITY_THRESHOLD", "500"))
    if model is None:
        try:
            model = load_model()
        except Exception:
            logger.exception("Model could not be loaded")
    metrics.init_metrics(app, model)

    @app.get("/health")
    def health():
        if model is None:
            return jsonify(status="unhealthy", reason="model not loaded"), 503
        return jsonify(status="healthy")

    @app.get("/model-info")
    def model_info():
        if model is None:
            return jsonify(error="model not loaded"), 503
        return jsonify(
            model_type=type(model.model).__name__,
            model_version=model.version,
            input_shape=list(EXPECTED_SHAPE),
            features=[name.lower() for name in FEATURES],
            forecast_minutes_ahead=15,
            capacity_threshold=threshold,
        )

    @app.post("/predict")
    def predict():
        if model is None:
            return jsonify(error="model not loaded"), 503
        if not request.is_json:
            return jsonify(error="Content-Type must be application/json"), 415
        try:
            sequence = parse_sequence(request.get_json(silent=True))
        except ValueError as error:
            metrics.DATA_QUALITY_FAILURES.inc()
            return jsonify(error=str(error)), 400
        flows = model.predict(sequence)
        alerts = [
            {"sensor_id": i, "predicted_flow": round(float(f), 2)}
            for i, f in enumerate(flows)
            if f > threshold
        ]
        metrics.PREDICTIONS.labels(model.version).inc()
        metrics.CONGESTED_SENSORS.set(len(alerts))
        # Log metadata only, never the request body
        logger.info("prediction version=%s alerts=%d", model.version, len(alerts))
        return jsonify(
            model_version=model.version,
            forecast_minutes_ahead=15,
            predictions=[round(float(f), 2) for f in flows],
            capacity_threshold=threshold,
            alerts=alerts,
        )

    @app.errorhandler(HTTPException)
    def http_error(error):
        return jsonify(error=error.description), error.code

    @app.errorhandler(Exception)
    def server_error(error):
        logger.exception("Unhandled error")
        return jsonify(error="internal server error"), 500

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    create_app().run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
