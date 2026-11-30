
import numpy as np
import pandas as pd
import pytest

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


# Helper: create training data
def create_training_data():
    x_train = np.array([
        [1, 2],
        [2, 3],
        [8, 9],
        [9, 10],
    ])
    y_train = np.array([0, 0, 1, 1])

    return x_train, y_train


# Helper: create a temporary churn dataset
def create_dataset(path):
    data = pd.DataFrame({
        "RowNumber": range(1, 11),
        "CustomerId": range(1001, 1011),
        "Surname": ["Smith"] * 10,
        "Geography": ["France"] * 10,
        "Gender": ["Male", "Female"] * 5,
        "Age": [None, 35, 40, 45, 30, 50, 25, 38, 42, 33],
        "Tenure": range(1, 11),
        "Balance": [1000, 2000, 3000, 4000, 5000,
                    6000, 7000, 8000, 9000, 10000],
        "NumOfProducts": [1, 2] * 5,
        "HasCrCard": [1, 0] * 5,
        "IsActiveMember": [1, 0] * 5,
        "EstimatedSalary": [20000, 30000, 40000, 50000, 60000,
                            70000, 80000, 90000, 100000, 110000],
        "Exited": [0, 1] * 5,
    })

    data.to_csv(path, index=False)


# 1. PREPARE DATA

def test_prepare_data_normal(tmp_path, monkeypatch):
    dataset_path = tmp_path / "test_dataset.csv"
    create_dataset(dataset_path)

    monkeypatch.chdir(tmp_path)

    x_train, x_test, y_train, y_test = prepare_data(str(dataset_path))

    assert x_train.shape[1] == 8
    assert x_test.shape[1] == 8

    # One row contains a missing value and should be removed.
    assert len(x_train) + len(x_test) == 9

    assert len(x_train) == len(y_train)
    assert len(x_test) == len(y_test)

    # Check that the scaler was saved.
    assert (tmp_path / "scaler.joblib").exists()


def test_prepare_data_missing_file(tmp_path):
    missing_file = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        prepare_data(str(missing_file))


# 2. TRAIN MODEL

def test_train_model_normal():
    x_train, y_train = create_training_data()

    model = train_model(x_train, y_train)

    predictions = model.predict(x_train)

    assert model is not None
    assert len(predictions) == len(y_train)


def test_train_model_empty_data():
    x_train = np.empty((0, 2))
    y_train = np.array([])

    with pytest.raises(ValueError):
        train_model(x_train, y_train)


# 3. EVALUATE MODEL

def test_evaluate_model_normal():
    x_train, y_train = create_training_data()

    model = train_model(x_train, y_train)

    x_test = np.array([
        [1, 2],
        [9, 10],
    ])
    y_test = np.array([0, 1])

    accuracy = evaluate_model(model, x_test, y_test)

    assert accuracy == 1.0


def test_evaluate_model_empty_data():
    x_train, y_train = create_training_data()
    model = train_model(x_train, y_train)

    x_test = np.empty((0, 2))
    y_test = np.array([])

    with pytest.raises(ValueError):
        evaluate_model(model, x_test, y_test)


# 4. SAVE MODEL

def test_save_model_normal(tmp_path):
    x_train, y_train = create_training_data()
    model = train_model(x_train, y_train)

    model_path = tmp_path / "test_model.joblib"

    save_model(model, str(model_path))

    assert model_path.exists()


def test_save_model_invalid_path(tmp_path):
    x_train, y_train = create_training_data()
    model = train_model(x_train, y_train)

    invalid_path = tmp_path / "missing_directory" / "model.joblib"

    with pytest.raises(FileNotFoundError):
        save_model(model, str(invalid_path))


# 5. LOAD MODEL

def test_load_model_normal(tmp_path):
    x_train, y_train = create_training_data()
    model = train_model(x_train, y_train)

    model_path = tmp_path / "test_model.joblib"

    save_model(model, str(model_path))
    loaded_model = load_model(str(model_path))

    assert loaded_model is not None
    np.testing.assert_array_equal(
        model.predict(x_train),
        loaded_model.predict(x_train),
    )


def test_load_model_missing_file(tmp_path):
    missing_path = tmp_path / "missing_model.joblib"

    with pytest.raises(FileNotFoundError):
        load_model(str(missing_path))

