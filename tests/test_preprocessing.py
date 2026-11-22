
import numpy as np

from src.data.create_sequences import (
    create_sequences,
    create_evaluation_sequences
)


def test_create_sequences():

    data = np.random.rand(30, 4, 3)

    X, y = create_sequences(
        data,
        lookback=12,
        horizon=3
    )

    assert X.shape == (16, 12, 4, 3)
    assert y.shape == (16, 4)


def test_evaluation_sequences():

    previous_data = np.random.rand(30, 4, 3)
    current_data = np.random.rand(10, 4, 3)

    X, y = create_evaluation_sequences(
        previous_data,
        current_data,
        lookback=12,
        horizon=3
    )

    assert X.shape == (10, 12, 4, 3)
    assert y.shape == (10, 4)


def test_sequence_targets():

    data = np.random.rand(30, 4, 3)

    X, y = create_sequences(
        data,
        lookback=12,
        horizon=3
    )

    np.testing.assert_array_equal(
        y[0],
        data[14, :, 0]
    )
