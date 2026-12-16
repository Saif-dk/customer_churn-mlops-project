import os
import subprocess
import tempfile
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def configure_mlflow():
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://127.0.0.1:5000",
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("customer-churn-prediction")


def get_git_commit():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def prepare_data(data_path="Churn_Modelling.csv"):

    encoder = LabelEncoder()

    data = pd.read_csv(data_path)

    data = data.drop(["Surname", "Geography"], axis=1)

    data["Gender"] = encoder.fit_transform(data["Gender"])

    data = data.dropna()

    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    scaler = StandardScaler()

    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    joblib.dump(scaler, "scaler.joblib")

    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(
    x_train,
    y_train,
    log_to_mlflow=False,
    n_estimators=100,
    max_depth=None,
    random_state=1,
    test_size=0.2,
    run_name="random-forest-baseline",
):
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )

    model.fit(x_train, y_train)

    if log_to_mlflow:
        configure_mlflow()

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(
                {
                    "max_depth": max_depth,
                    "n_estimators": n_estimators,
                    "random_state": random_state,
                    "test_size": test_size,
                    "training_rows": len(x_train),
                    "number_of_features": x_train.shape[1],
                }
            )

            mlflow.set_tags(
                {
                    "author": "ESPRIT student",
                    "model_type": "RandomForestClassifier",
                    "git_commit": get_git_commit(),
                }
            )

            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                input_example=x_train[:5],
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )

            return model, run.info.run_id, model_info.model_id

    return model


def evaluate_model(
    model,
    x_test,
    y_test,
    run_id=None,
    model_id=None,
    log_to_mlflow=False,
):
    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")

    if log_to_mlflow and run_id:
        configure_mlflow()

        metrics = {
            "accuracy": accuracy,
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1_score": f1_score(y_test, y_pred, zero_division=0),
        }

        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(metrics)

            if model_id:
                mlflow.log_metrics(metrics, model_id=model_id)

            with tempfile.TemporaryDirectory() as temp_dir:
                temp_path = Path(temp_dir)

                matrix_path = temp_path / "confusion_matrix.csv"
                report_path = temp_path / "classification_report.txt"

                np.savetxt(
                    matrix_path,
                    confusion_matrix(y_test, y_pred),
                    delimiter=",",
                    fmt="%d",
                )

                report_path.write_text(
                    classification_report(
                        y_test,
                        y_pred,
                        zero_division=0,
                    )
                )

                mlflow.log_artifact(str(matrix_path))
                mlflow.log_artifact(str(report_path))

    return accuracy


def save_model(model, model_path="model.joblib"):

    joblib.dump(model, model_path)

    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):

    model = joblib.load(model_path)

    print(f"Model loaded from {model_path}")

    return model
