
import numpy as np
import pandas as pd

from evidently import Report
from evidently.presets import DataDriftPreset


def run_data_drift():

    # Load preprocessed traffic data
    data = np.load("data/processed/traffic_splits.npz")

    train = data["train"]
    test = data["test"]

    # Convert sensor observations into tabular data
    columns = ["flow", "occupancy", "speed"]

    reference_data = pd.DataFrame(
        train.reshape(-1, 3),
        columns=columns
    )

    current_data = pd.DataFrame(
        test.reshape(-1, 3),
        columns=columns
    )

    # Sample data for efficient drift analysis
    reference_data = reference_data.sample(
        n=50000, random_state=42
    )

    current_data = current_data.sample(
        n=50000, random_state=42
    )

    print("Reference data:", reference_data.shape)
    print("Current data:", current_data.shape)

    # Generate Evidently drift report
    report = Report([
        DataDriftPreset()
    ])

    result = report.run(
        current_data,
        reference_data
    )

    # Save HTML report
    result.save_html("reports/data_drift_report.html")

    print("Data drift report generated successfully!")
    print("Saved at: reports/data_drift_report.html")


if __name__ == "__main__":
    run_data_drift()
