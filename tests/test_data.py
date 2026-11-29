import numpy as np
import pytest

from src.data.validation import validate_array

LIMITS = {
    "sensors": 4, "min_time_steps": 20,
    "flow": [0, 2000], "occupancy": [0, 1], "speed": [0, 150],
}


def good_data():
    data = np.zeros((30, 4, 3))
    data[:] = [200, 0.05, 60]
    return data


def test_valid_data_passes():
    assert validate_array(good_data(), LIMITS) == 120


@pytest.mark.parametrize(
    "column,value", [(0, -1), (1, 1.5), (2, 500), (0, np.nan), (2, np.inf)]
)
def test_bad_values_fail(column, value):
    data = good_data()
    data[3, 1, column] = value
    with pytest.raises(ValueError):
        validate_array(data, LIMITS)


@pytest.mark.parametrize("shape", [(30, 5, 3), (30, 4, 2), (5, 4, 3)])
def test_bad_shape_fails(shape):
    with pytest.raises(ValueError):
        validate_array(np.zeros(shape), LIMITS)
