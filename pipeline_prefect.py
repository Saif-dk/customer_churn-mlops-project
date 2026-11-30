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
            "-r",
            "-ll",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
        ],
        check=True,
    )


# Task 10: Run unit tests
@task(name="Run Unit Tests")
def run_unit_tests():

    subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "test_model_pipeline.py"], check=True
    )


# Flow 1: Complete ML pipeline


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


# Flow 4: Code quality pipeline
@flow(name="code")
def code_flow():
    retrieve_project()
    format_code()

    check_code_quality()

    security_check()

    run_unit_tests()


def main():

    parser = argparse.ArgumentParser(description="Prefect ML Pipeline")

    parser.add_argument(
        "--flow",
        required=True,
        choices=["all", "entrainement", "evaluate", "code"],
        help="Choose which pipeline to execute",
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow == "entrainement":
        train_flow()

    elif args.flow == "evaluate":
        evaluate_flow()

    elif args.flow == "code":
        code_flow()


if __name__ == "__main__":
    main()
