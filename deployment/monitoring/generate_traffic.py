"""Send requests to the API to fill the dashboard, or to trigger the error alert.

Normal traffic:  python deployment/monitoring/generate_traffic.py
Alert demo:      python deployment/monitoring/generate_traffic.py --bad
"""
import argparse
import json
import time
import urllib.error
import urllib.request

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--bad", action="store_true", help="send invalid requests")
parser.add_argument("--seconds", type=int, default=120)
args = parser.parse_args()

test = None if args.bad else np.load("data/processed/traffic_splits.npz")["test"]
end = time.time() + args.seconds
sent = 0
while time.time() < end:
    if args.bad:
        payload = {}
    else:
        start = sent % (len(test) - 12)
        payload = {"sequence": test[start:start + 12].tolist()}
    request = urllib.request.Request(
        "http://127.0.0.1:8000/predict",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            status = response.status
    except urllib.error.HTTPError as error:
        status = error.code
    sent += 1
    if sent % 20 == 0:
        print(f"sent {sent} requests, last status {status}")
    time.sleep(0.5)
print(f"Done: {sent} requests")
