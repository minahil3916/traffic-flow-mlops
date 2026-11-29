"""Evidently data quality and drift check against the training data.

    python -m src.monitoring.monitor              # compare the latest window
    python -m src.monitoring.monitor --simulate   # same window with artificial drift
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config

COLUMNS = ["flow", "occupancy", "speed"]


def to_frame(data, sample_size, seed=42):
    frame = pd.DataFrame(data.reshape(-1, 3), columns=COLUMNS)
    return frame.sample(n=min(sample_size, len(frame)), random_state=seed).astype(float)


def simulate_drift(frame):
    """Heavier, slower traffic than the model was trained on."""
    shifted = frame.copy()
    shifted["flow"] *= 1.5
    shifted["occupancy"] += 0.02
    shifted["speed"] *= 0.8
    return shifted


def summarize(report, share_threshold):
    """Turn Evidently's result dictionary into the numbers the pipeline needs."""
    columns, share = {}, None
    for metric in report["metrics"]:
        config = metric["config"]
        if config["type"].endswith(":DriftedColumnsCount"):
            share = float(metric["value"]["share"])
        elif config["type"].endswith(":ValueDrift"):
            score = float(metric["value"])
            # Distance methods drift above the threshold, p-value tests below it
            is_p_value = "p_value" in config.get("method", "").replace("-", "_")
            drifted = score < config["threshold"] if is_p_value else score >= config["threshold"]
            columns[config["column"]] = {"score": score, "drifted": bool(drifted)}
    if share is None:
        raise ValueError("The report does not contain a drifted column count")
    return {
        "drift_share": share,
        "share_threshold": share_threshold,
        "drift_detected": share >= share_threshold,
        "columns": columns,
    }


def run(simulate=False):
    from evidently import Report
    from evidently.presets import DataDriftPreset, DataSummaryPreset

    config = load_config()
    settings = config["drift"]
    splits = np.load(config["paths"]["splits"])
    reference = to_frame(splits["train"], settings["sample_size"])
    current = to_frame(splits["test"], settings["sample_size"])
    if simulate:
        current = simulate_drift(current)

    result = Report([DataDriftPreset(), DataSummaryPreset()]).run(current, reference)
    output = Path(settings["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    result.save_html(str(output / "drift_report.html"))

    status = summarize(result.dict(), settings["share_threshold"])
    status.update(
        checked_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        simulated=simulate,
        rows=len(current),
        missing_share=float(current.isna().mean().mean()),
    )
    (output / "drift_status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status, indent=2))
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true", help="inject artificial drift")
    run(parser.parse_args().simulate)
