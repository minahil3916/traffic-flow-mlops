"""Schema and quality checks for the raw traffic data (Pandera)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa

from src.config import load_config


def build_schema(limits):
    return pa.DataFrameSchema(
        {
            name: pa.Column(float, pa.Check.in_range(*limits[name]), nullable=False)
            for name in ("flow", "occupancy", "speed")
        },
        strict=True,
    )


def validate_array(data, limits):
    """Check an array shaped (time steps, sensors, 3). Raises ValueError if invalid."""
    if data.ndim != 3 or data.shape[1:] != (limits["sensors"], 3):
        raise ValueError(f"Expected (time, {limits['sensors']}, 3), got {data.shape}")
    if len(data) < limits["min_time_steps"]:
        raise ValueError(f"Not enough history: {len(data)} time steps")
    if not np.isfinite(data).all():
        raise ValueError("Data contains missing or infinite values")
    frame = pd.DataFrame(data.reshape(-1, 3).astype(float), columns=["flow", "occupancy", "speed"])
    try:
        build_schema(limits).validate(frame, lazy=True)
    except pa.errors.SchemaErrors as error:
        columns = sorted(set(error.failure_cases["column"].astype(str)))
        raise ValueError(f"Out-of-range values in: {', '.join(columns)}") from None
    return len(frame)


if __name__ == "__main__":
    config = load_config()
    try:
        rows = validate_array(
            np.load(config["paths"]["raw_data"])["data"], config["validation"]
        )
    except ValueError as problem:
        sys.exit(f"Data validation FAILED: {problem}")
    Path(config["paths"]["validation_report"]).write_text(
        json.dumps({"passed": True, "readings": rows}, indent=2) + "\n"
    )
    print(f"Data validation passed: {rows:,} readings")
