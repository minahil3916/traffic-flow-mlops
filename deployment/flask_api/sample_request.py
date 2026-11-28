"""Send 12 real test-set readings to the running API and compare with actual flow."""
import json
import os
import urllib.request

import numpy as np

test = np.load("data/processed/traffic_splits.npz")["test"]
body = json.dumps({"sequence": test[:12].tolist()}).encode()
request = urllib.request.Request(
    os.getenv("API_URL", "http://127.0.0.1:8000") + "/predict",
    data=body,
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=60) as response:
    result = json.load(response)

predicted = np.array(result["predictions"])
actual = test[14, :, 0]  # 15 minutes after the last input reading
print("Model version:", result["model_version"])
print("Sensors predicted:", len(predicted))
print("MAE for this sample:", round(float(np.abs(predicted - actual).mean()), 2))
print("Congestion alerts:", len(result["alerts"]))
for i in range(5):
    print(f"Sensor {i}: predicted={predicted[i]:.1f} actual={actual[i]:.1f}")
