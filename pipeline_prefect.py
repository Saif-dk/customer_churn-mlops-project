import argparse
import subprocess
import sys
from pathlib import Path

from prefect import task, flow

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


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
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        check=True,
    )
    print("Dependencies installed.")


# Task 2: Prepare the dataset
@task(name="Prepare Data")
def prepare_data_task():
    return prepare_data()


# Task 3: Train the model
@task(name="Train Model")
def train_model_task(
    x_train,
    y_train,
    n_estimators=100,
    max_depth=None,
    run_name="random-forest-baseline",
):
    model, run_id, model_id = train_model(
        x_train,
        y_train,
        log_to_mlflow=True,
        n_estimators=n_estimators,
        max_depth=max_depth,
        run_name=run_name,
    )

    return model, run_id, model_id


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
def evaluate_model_task(
    model,
    x_test,
    y_test,
    run_id=None,
    model_id=None,
):
    accuracy = evaluate_model(
        model,
        x_test,
        y_test,
        run_id=run_id,
        model_id=model_id,
        log_to_mlflow=run_id is not None,
    )

    return accuracy


# Task 7: Predict customer churn
@task(name="Predict Customer Churn")
def predict_model_task(model, x_data):
    predictions = model.predict(x_data)
    return predictions


# Task 8: Save predictions
@task(name="Save Predictions")
def save_predictions_task(predictions):
    import pandas as pd

    results = pd.DataFrame({"Prediction": predictions})
    results.to_csv("predictions.csv", index=False)

    print("Predictions saved to predictions.csv")


# Task 9: Clean generated files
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


# Task 10: Format Python code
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


# Task 11: Check code quality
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


# Task 12: Security check
@task(name="Security Check")
def security_check():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "bandit",
        ]
    )


# Task 13: Run unit tests
@task(name="Run Unit Tests")
def run_unit_tests():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "test_model_pipeline.py",
        ],
        check=True,
    )


# Flow: Install dependencies
@flow(name="install")
def install_flow():
    retrieve_project()
    install_dependencies()


# Flow: Clean generated files
@flow(name="clean")
def clean_flow():
    clean_generated_files()


# Flow: Complete ML pipeline
@flow(name="all")
def all_flow():
    retrieve_project()
    install_dependencies()

    code_flow()

    x_train, x_test, y_train, y_test = prepare_data_task()

    model, run_id, model_id = train_model_task(
        x_train,
        y_train,
    )

    save_model_task(model)

    evaluate_model_task(
        model,
        x_test,
        y_test,
        run_id,
        model_id,
    )


# Flow: Training pipeline
@flow(name="entrainement")
def train_flow(
    n_estimators=100,
    max_depth=None,
    run_name="random-forest-baseline",
):
    x_train, x_test, y_train, y_test = prepare_data_task()

    model, run_id, model_id = train_model_task(
        x_train,
        y_train,
        n_estimators=n_estimators,
        max_depth=max_depth,
        run_name=run_name,
    )

    save_model_task(model)

    Path("mlflow_run_id.txt").write_text(run_id)
    Path("mlflow_model_id.txt").write_text(model_id)

    print(f"MLflow Run ID: {run_id}")
    print(f"MLflow Model ID: {model_id}")


# Flow: Start MLflow server
@flow(name="start-mlflow")
def start_mlflow_flow():
    subprocess.run(
        ["make", "mlflow"],
        check=True,
    )


# Flow: Evaluation pipeline
@flow(name="evaluate")
def evaluate_flow():
    run_id_path = Path("mlflow_run_id.txt")
    model_id_path = Path("mlflow_model_id.txt")

    if not run_id_path.exists():
        raise FileNotFoundError("No MLflow run ID found. Run the training flow first.")

    if not model_id_path.exists():
        raise FileNotFoundError(
            "No MLflow model ID found. Run the training flow first."
        )

    run_id = run_id_path.read_text().strip()
    model_id = model_id_path.read_text().strip()

    _, x_test, _, y_test = prepare_data_task()

    model = load_model_task()

    evaluate_model_task(
        model,
        x_test,
        y_test,
        run_id,
        model_id,
    )


# Flow: Prediction pipeline
@flow(name="predict")
def predict_flow():
    retrieve_project()
    install_dependencies()

    _, x_test, _, _ = prepare_data_task()

    model = load_model_task()

    predictions = predict_model_task(model, x_test)

    save_predictions_task(predictions)


# Flow: Code quality pipeline
@flow(name="code")
def code_flow():
    retrieve_project()
    format_code()
    check_code_quality()
    security_check()
    run_unit_tests()


# Flow: Launch FastAPI application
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
            "start-mlflow",
        ],
        help="Choose which pipeline to execute",
    )

    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Number of trees in the Random Forest",
    )

    parser.add_argument(
        "--max-depth",
        type=int,
        default=None,
        help="Maximum depth of each tree",
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default="random-forest-baseline",
        help="Name of the MLflow run",
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow == "entrainement":
        train_flow(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            run_name=args.run_name,
        )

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

    elif args.flow == "start-mlflow":
        start_mlflow_flow()


if __name__ == "__main__":
    main()
