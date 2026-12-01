import argparse
import subprocess
import sys

from prefect import task, flow

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)
from pathlib import Path


# Task 0: Retrieve the latest project version from GitHub
@task(name="Retrieve Project from Git")
def retrieve_project():
    project_dir = Path(__file__).resolve().parent

    subprocess.run(
        ["git", "-C", str(project_dir), "pull", "origin", "main"],
        check=True,
    )

    print("Project updated from GitHub.")


# Task 1: Install project dependencies
@task(name="Install Dependencies")
def install_dependencies():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True
    )
    print("Dependencies installed.")


# Task 2: Prepare the dataset
@task(name="Prepare Data")
def prepare_data_task():
    return prepare_data()


# Task 3: Train the model
@task(name="Train Model")
def train_model_task(x_train, y_train):
    model = train_model(x_train, y_train)
    return model


# Task 4: Save the model
@task(name="Save Model")
def save_model_task(model):
    save_model(model)


# Task 5: Load the model
@task(name="Load Model")
def load_model_task():
    return load_model()


# Task 6: Evaluate the model
@task(name="Evaluate Model")
def evaluate_model_task(model, x_test, y_test):
    accuracy = evaluate_model(model, x_test, y_test)
    return accuracy


# Predict
@task(name="Predict Customer Churn")
def predict_model_task(model, x_data):
    predictions = model.predict(x_data)
    return predictions


# save predictions


@task(name="Save Predictions")
def save_predictions_task(predictions):
    import pandas as pd

    results = pd.DataFrame({"Prediction": predictions})

    results.to_csv("predictions.csv", index=False)
    print("Predictions saved to predictions.csv")


# Task 11: Clean generated files
@task(name="Clean Generated Files")
def clean_generated_files():
    files_to_remove = [
        "model.joblib",
        "scaler.joblib",
        "predictions.csv",
    ]

    for filename in files_to_remove:
        file_path = Path(filename)

        if file_path.exists():
            file_path.unlink()
            print(f"Removed: {filename}")
        else:
            print(f"Not found: {filename}")

    print("Cleaning completed.")


# Task 7: Format Python code
@task(name="Format Code")
def format_code():

    subprocess.run(
        [
            sys.executable,
            "-m",
            "black",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
        ],
        check=True,
    )
# Task 8: Check code quality
@task(name="Code Quality")
def check_code_quality():

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pylint",
            "--fail-under=0",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
        ],
        check=True,
    )


# Task 9: check security
@task(name="Security Check")
def security_check():

    subprocess.run(
        [
            sys.executable,
            "-m",
            "bandit",
])
# Task 10: Run unit tests
@task(name="Run Unit Tests")
def run_unit_tests():

    subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "test_model_pipeline.py"], check=True
    )


# Flow 1: Complete ML pipeline


# Flow: Install dependencies (manual)
@flow(name="install")
def install_flow():
    retrieve_project()
    install_dependencies()


# Flow: Clean generated files (manual)
@flow(name="clean")
def clean_flow():
    clean_generated_files()


@flow(name="all")
def all_flow():
    retrieve_project()
    # Install dependencies
    install_dependencies()

    # Run code quality and security checks
    code_flow()

    # Prepare data
    x_train, x_test, y_train, y_test = prepare_data_task()

    # Train model
    model = train_model_task(x_train, y_train)

    # Save model
    save_model_task(model)

    # Load model
    loaded_model = load_model_task()

    # Evaluate model
    evaluate_model_task(loaded_model, x_test, y_test)


# Flow 2: Training pipeline
@flow(name="entrainement")
def train_flow():
    retrieve_project()
    install_dependencies()

    x_train, x_test, y_train, y_test = prepare_data_task()

    model = train_model_task(x_train, y_train)

    save_model_task(model)


# Flow 3: Evaluation pipeline
@flow(name="evaluate")
def evaluate_flow():
    retrieve_project()
    install_dependencies()

    x_train, x_test, y_train, y_test = prepare_data_task()

    model = load_model_task()

    evaluate_model_task(model, x_test, y_test)


# prediction flow
@flow(name="predict")
def predict_flow():
    retrieve_project()

    install_dependencies()

    _, x_test, _, _ = prepare_data_task()

    model = load_model_task()

    predictions = predict_model_task(model, x_test)

    save_predictions_task(predictions)


# Flow 4: Code quality pipeline
@flow(name="code")
def code_flow():
    retrieve_project()
    format_code()

    check_code_quality()

    security_check()

    run_unit_tests()
# Flow 5: Launch the FastAPI application
@flow(name="api")
def api_flow():

    project_dir = Path(__file__).resolve().parent

    subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8001",
        ],
        cwd=project_dir,
        check=True,
    )


def main():

    parser = argparse.ArgumentParser(description="Prefect ML Pipeline")

    parser.add_argument(
        "--flow",
        required=True,
        choices=[
            "all",
            "entrainement",
            "evaluate",
            "predict",
            "code",
            "install",
            "clean",
            "api",
        ],
        help="Choose which pipeline to execute",
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow == "entrainement":
        train_flow()

    elif args.flow == "evaluate":
        evaluate_flow()
    elif args.flow == "predict":
        predict_flow()
    elif args.flow == "code":
        code_flow()
    elif args.flow == "api":
        api_flow()
    elif args.flow == "install":
        install_flow()

    elif args.flow == "clean":
        clean_flow()


if __name__ == "__main__":
    main()
