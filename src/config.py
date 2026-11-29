"""Read the YAML configuration files."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
# Environment variables that redirect outputs, e.g. while training a candidate model
OVERRIDES = {"model": "PIPELINE_MODEL_PATH", "gate_report": "PIPELINE_GATE_REPORT"}


def load_config(name="pipeline_config"):
    with open(ROOT / "configs" / f"{name}.yaml") as handle:
        config = yaml.safe_load(handle)
    for key, variable in OVERRIDES.items():
        if "paths" in config and os.getenv(variable):
            config["paths"][key] = os.environ[variable]
    return config
