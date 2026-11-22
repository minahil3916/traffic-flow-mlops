
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from src.models.random_forest import (
    prepare_training_data,
    evaluate_model
)


def test_prepare_training_data():

    X = np.random.rand(20, 12, 4, 3)
    y = np.random.rand(20, 4)

    X_sample, y_sample = prepare_training_data(
        X, y, sample_size=50
    )

    assert X_sample.shape == (50, 36)
    assert y_sample.shape == (50,)


def test_random_forest_prediction():

    X = np.random.rand(100, 36)
    y = np.random.rand(100)

    model = RandomForestRegressor(
        n_estimators=5,
        random_state=42
    )

    model.fit(X, y)

    predictions = model.predict(X[:5])

    assert predictions.shape == (5,)
    assert np.isfinite(predictions).all()


def test_model_evaluation():

    X = np.random.rand(10, 12, 4, 3)
    y = np.random.rand(10, 4)

    model = RandomForestRegressor(
        n_estimators=5,
        random_state=42
    )

    training_X = np.random.rand(40, 36)
    training_y = np.random.rand(40)

    model.fit(training_X, training_y)

    mae, rmse = evaluate_model(
        model, X, y, flow_mean=200, flow_std=50
    )

    assert mae >= 0
    assert rmse >= 0
    assert np.isfinite(mae)
    assert np.isfinite(rmse)
