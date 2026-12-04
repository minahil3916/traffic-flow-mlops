"""Submit the compiled pipeline to Kubeflow and report the result.

Used by hand and by Airflow:  python kubeflow/run_pipeline.py --wait
"""
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from kfp import Client


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-size", type=int, default=150000)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--wait", action="store_true", help="wait for the run to finish")
    args = parser.parse_args()

    client = Client(host=os.getenv("KFP_ENDPOINT", "http://127.0.0.1:8081"))
    run = client.create_run_from_pipeline_package(
        str(Path(__file__).with_name("traffic_pipeline.yaml")),
        arguments={"sample_size": args.sample_size, "n_estimators": args.n_estimators},
        run_name=f"traffic-{datetime.now():%Y%m%d-%H%M%S}-n{args.sample_size}",
        experiment_name="traffic-flow",
        enable_caching=False,
    )
    print(f"Run ID: {run.run_id}", flush=True)
    if args.wait:
        state = client.wait_for_run_completion(run.run_id, timeout=3600).state
        print(f"Run state: {state}")
        if state != "SUCCEEDED":
            sys.exit(1)


if __name__ == "__main__":
    main()
