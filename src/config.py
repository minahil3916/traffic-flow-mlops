"""Read the YAML configuration files."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(name="pipeline_config"):
    with open(ROOT / "configs" / f"{name}.yaml") as handle:
        return yaml.safe_load(handle)
