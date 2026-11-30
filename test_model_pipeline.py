
import numpy as np

from model_pipeline import (
    train_model,
    evaluate_model,
    save_model,
    load_model
)


def test_train_model():

    x_train = np.array([
        [1, 2],
        [2, 3],
        [8, 9],
        [9, 10]
    ])

    y_train = np.array([0, 0, 1, 1])

    model = train_model(x_train, y_train)

    assert model is not None

    predictions = model.predict(x_train)

    assert len(predictions) == len(y_train)


def test_evaluate_model():

    x_test = np.array([
        [1, 2],
        [9, 10]
    ])

    y_test = np.array([0, 1])

    model = train_model(
        np.array([[1, 2], [2, 3], [8, 9], [9, 10]]),
        np.array([0, 0, 1, 1])
    )

    accuracy = evaluate_model(model, x_test, y_test)

    assert 0 <= accuracy <= 1


def test_save_and_load_model(tmp_path):

    x_train = np.array([
        [1, 2],
        [2, 3],
        [8, 9],
        [9, 10]
    ])

    y_train = np.array([0, 0, 1, 1])

    model = train_model(x_train, y_train)

    model_path = str(tmp_path / "test_model.joblib")

    save_model(model, model_path)

    loaded_model = load_model(model_path)

    assert loaded_model is not None
