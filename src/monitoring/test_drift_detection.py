
import numpy as np
import pandas as pd

from evidently import Report
from evidently.presets import DataDriftPreset


def test_artificial_drift():

    data = np.load("data/processed/traffic_splits.npz")

    train = data["train"]
    test = data["test"]

    columns = ["flow", "occupancy", "speed"]

    reference_data = pd.DataFrame(
        train.reshape(-1, 3),
        columns=columns
    )

    current_data = pd.DataFrame(
        test.reshape(-1, 3),
        columns=columns
    )

    reference_data = reference_data.sample(
        n=50000, random_state=42
    )

    current_data = current_data.sample(
        n=50000, random_state=42
    ).copy()

    # Artificially change the data distribution
    current_data["flow"] *= 1.5
    current_data["occupancy"] += 0.02
    current_data["speed"] *= 0.8

    print("Reference data:", reference_data.shape)
    print("Artificially shifted data:", current_data.shape)

    report = Report([
        DataDriftPreset()
    ])

    result = report.run(
        current_data,
        reference_data
    )

    result.save_html(
        "reports/artificial_drift_test_report.html"
    )

    print("Artificial drift test completed!")
    print("Report saved at: reports/artificial_drift_test_report.html")


if __name__ == "__main__":
    test_artificial_drift()
