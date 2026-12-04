# API reference and examples

Base URL: `http://<server-ip>:8000` (local: `http://127.0.0.1:8000`). Access to the AWS server is limited to approved IP addresses by the security group.

## Environment variables (names only)

| Name | Purpose | Default |
|---|---|---|
| `CAPACITY_THRESHOLD` | Predicted flow above this value creates an alert | `500` |
| `MODEL_PATH` | Path of the model file | `artifacts/random_forest.joblib` |
| `STATS_PATH` | Path of the normalization statistics | `reports/normalization_statistics.csv` |
| `MODEL_VERSION` | Version label returned by the API | hash of the model file |
| `PORT` | Port used by the development server | `8000` |
| `MLFLOW_TRACKING_URI` | MLflow server used by the training scripts | `http://127.0.0.1:5000` |

No secret values are stored in the repository. AWS access uses GitHub OIDC and IAM roles.

## GET /health

```bash
curl http://127.0.0.1:8000/health
```
```json
{"status": "healthy"}
```
Returns `503` with `{"status": "unhealthy", "reason": "model not loaded"}` if the model cannot be loaded.

## GET /model-info

```bash
curl http://127.0.0.1:8000/model-info
```
```json
{
  "model_type": "RandomForestRegressor",
  "model_version": "7dd397ca362b",
  "input_shape": [12, 307, 3],
  "features": ["flow", "occupancy", "speed"],
  "forecast_minutes_ahead": 15,
  "capacity_threshold": 500.0
}
```

## POST /predict

The body is a JSON object with one field, `sequence`: the last 12 readings (one hour at 5 minutes) for all 307 sensors, each reading being `[flow, occupancy, speed]`. The shape is `12 x 307 x 3`, so the easiest way to send a real request is the sample script, which uses 12 readings from the test set:

```bash
python deployment/flask_api/sample_request.py
```

For a remote server: `API_URL=http://<server-ip>:8000 python deployment/flask_api/sample_request.py`.

Response (shortened):
```json
{
  "model_version": "7dd397ca362b",
  "forecast_minutes_ahead": 15,
  "predictions": [182.4, 201.77, "... 307 values"],
  "capacity_threshold": 500.0,
  "alerts": [{"sensor_id": 41, "predicted_flow": 512.3}]
}
```
`predictions` holds the predicted flow for each sensor 15 minutes ahead. `alerts` lists the sensors whose prediction is above the capacity threshold.

## Error responses

| Request | Status | Body |
|---|---|---|
| Missing `sequence`, or not a JSON object | 400 | `{"error": "Body must be a JSON object with a 'sequence' field"}` |
| Wrong shape | 400 | `{"error": "'sequence' must have shape (12, 307, 3), got (2, 2, 2)"}` |
| Text or null values | 400 | `{"error": "'sequence' must contain only numbers"}` |
| Negative or non-finite values | 400 | `{"error": "'sequence' values must be finite and non-negative"}` |
| Content type is not JSON | 415 | `{"error": "Content-Type must be application/json"}` |
| Body larger than 2 MB | 413 | `{"error": ...}` |
| Model not loaded | 503 | `{"error": "model not loaded"}` |

Example of a rejected request:
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"sequence": [[[1,2,3]]]}'
```
```json
{"error": "'sequence' must have shape (12, 307, 3), got (1, 1, 3)"}
```

## GET /metrics

Prometheus metrics: request count and errors, latency, predictions per model version, data-quality failures and the number of sensors above the threshold. Request bodies are never logged.
