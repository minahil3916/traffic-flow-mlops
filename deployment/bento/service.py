"""BentoML service with the same input and output format as the Flask API."""
import os

import bentoml
import joblib

from deployment.flask_api.app import parse_sequence
from deployment.flask_api.model_loader import TrafficModel

# Set BENTO_MODEL_TAG to an approved version; "latest" is for development
MODEL_TAG = os.getenv("BENTO_MODEL_TAG", "traffic_rf:latest")


@bentoml.service(name="traffic_forecast", traffic={"timeout": 60})
class TrafficService:
    stored = bentoml.models.BentoModel(MODEL_TAG)

    def __init__(self):
        metadata = self.stored.info.metadata
        self.model = TrafficModel(
            joblib.load(self.stored.path_of("model.joblib")),
            metadata["mean"],
            metadata["std"],
            metadata["model_version"],
        )
        self.threshold = float(os.getenv("CAPACITY_THRESHOLD", "500"))

    @bentoml.api
    def predict(self, sequence: list) -> dict:
        try:
            array = parse_sequence({"sequence": sequence})
        except ValueError as error:
            raise bentoml.exceptions.InvalidArgument(str(error)) from None
        flows = self.model.predict(array)
        return {
            "model_version": self.model.version,
            "forecast_minutes_ahead": 15,
            "predictions": [round(float(f), 2) for f in flows],
            "capacity_threshold": self.threshold,
            "alerts": [
                {"sensor_id": i, "predicted_flow": round(float(f), 2)}
                for i, f in enumerate(flows)
                if f > self.threshold
            ],
        }

    @bentoml.api(route="/model-info")
    def model_info(self) -> dict:
        return {
            "model_version": self.model.version,
            "bento_model_tag": str(self.stored.tag),
        }
