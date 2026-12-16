# Customer Churn Prediction – MLOps Project

An end-to-end MLOps project that predicts whether a bank customer will leave (churn). It covers the full lifecycle: data preparation, model training, experiment tracking with **MLflow**, pipeline orchestration and scheduling with **Prefect**, a **FastAPI** prediction service, a **Streamlit** web interface, automated code-quality checks and unit tests, and a **GitHub webhook** that triggers the pipeline on every push to `main`.

---

## Table of Contents

- [Overview](#overview)
- [Tech Stack](#tech-stack)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Getting Started](#getting-started)
- [Usage](#usage)
  - [1. Command-line pipeline](#1-command-line-pipeline)
  - [2. MLflow tracking](#2-mlflow-tracking)
  - [3. Prefect orchestration](#3-prefect-orchestration)
  - [4. Prediction API](#4-prediction-api)
  - [5. Streamlit app](#5-streamlit-app)
  - [6. GitHub webhook trigger](#6-github-webhook-trigger)
- [Testing and Code Quality](#testing-and-code-quality)
- [Ports Reference](#ports-reference)

---

## Overview

The model is a **Random Forest classifier** trained on the public *Churn Modelling* bank dataset. Given a customer's profile, it predicts:

- `1` → the customer will leave
- `0` → the customer will stay

Around the model, the project implements a small but realistic MLOps workflow:

| Stage | What it does |
|---|---|
| Data prep | Cleans the data, encodes `Gender`, splits train/test, scales features |
| Training | Trains a Random Forest with configurable hyperparameters |
| Tracking | Logs parameters, metrics, the model, and evaluation artifacts to MLflow |
| Orchestration | Prefect flows for install, train, evaluate, predict, quality checks, and serving |
| Scheduling | Prefect deployments with cron schedules (timezone `Africa/Tunis`) |
| Serving | FastAPI `/predict` endpoint + Streamlit UI |
| CI trigger | Flask webhook that launches a Prefect run when code is pushed to `main` |
| Quality | `black`, `pylint`, `bandit`, `flake8`, and `pytest` |

## Tech Stack

- **Language:** Python
- **ML:** scikit-learn, pandas, NumPy, joblib
- **Experiment tracking:** MLflow
- **Orchestration:** Prefect
- **Serving:** FastAPI (Uvicorn), Streamlit
- **Automation:** Flask webhook, Makefile
- **Quality and testing:** pytest, black, pylint, flake8, bandit

## Architecture

```
                 ┌────────────────────┐
  git push ────► │  GitHub webhook    │ (webhook.py, Flask, :8000)
  to main        └─────────┬──────────┘
                           │ triggers
                           ▼
                 ┌────────────────────┐        ┌────────────────────┐
                 │  Prefect flows     │ ─────► │  MLflow server     │
                 │  (pipeline_prefect)│  logs  │  (:5000, SQLite)   │
                 └─────────┬──────────┘        └────────────────────┘
                           │ produces
                           ▼
                 model.joblib + scaler.joblib
                           │ loaded by
                           ▼
                 ┌────────────────────┐        ┌────────────────────┐
                 │  FastAPI  /predict │ ◄───── │  Streamlit UI      │
                 │  (app.py, :8001)   │        │  (:8501)           │
                 └────────────────────┘        └────────────────────┘
```

## Project Structure

```
.
├── Churn_Modelling.csv        # Dataset (10,000 bank customers)
├── model_pipeline.py          # Core ML logic: prepare, train, evaluate, save, load (+ MLflow logging)
├── main.py                    # Simple CLI for the ML pipeline (--prepare/--train/--evaluate/--load)
├── pipeline_prefect.py        # Prefect tasks and flows (train, evaluate, predict, code checks, API...)
├── deploiement_prefect.py     # Prefect deployments with cron schedules
├── app.py                     # FastAPI prediction service
├── streamlit_app.py           # Streamlit front-end that calls the API
├── webhook.py                 # Flask GitHub webhook → triggers a Prefect deployment
├── test_model_pipeline.py     # Unit tests for the ML pipeline
├── test_env.py                # Quick check that the environment is set up
├── Makefile                   # Start/stop the local MLflow server
├── requirements.txt           # Python dependencies
└── predictions.csv            # Example batch-prediction output
```

## Dataset

`Churn_Modelling.csv` contains 10,000 bank customers. The target column is **`Exited`** (1 = left the bank).

**Preprocessing** (`prepare_data` in `model_pipeline.py`):

1. Drop `Surname` and `Geography`
2. Label-encode `Gender` (`Female = 0`, `Male = 1`)
3. Drop rows with missing values
4. Drop `RowNumber`, `CustomerId`, and the target `Exited` from the features
5. Split 80% train / 20% test (`random_state=1`)
6. Standardize features with `StandardScaler` (saved to `scaler.joblib`)

**Model input features (9):** `CreditScore`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`.

## Getting Started

### Prerequisites

- Python 3.9+
- `git` and `make`

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/Saif-dk/customer_churn-mlops-project.git
cd customer_churn-mlops-project

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install the serving/webhook dependencies
pip install fastapi uvicorn flask
```

> **Note:** `fastapi`, `uvicorn`, and `flask` are used by `app.py` and `webhook.py` but are not listed in `requirements.txt`, so install them separately (or add them to the file).

Verify the setup:

```bash
python test_env.py
```

## Usage

### 1. Command-line pipeline

`main.py` runs the basic pipeline steps:

```bash
python main.py --prepare     # Prepare data (also saves scaler.joblib)
python main.py --train       # Train and save model.joblib
python main.py --evaluate    # Evaluate the saved model (prints accuracy)
python main.py --load        # Load the saved model
```

Flags can be combined, e.g. `python main.py --train --evaluate`.

### 2. MLflow tracking

Start (or stop) the local MLflow server with the Makefile:

```bash
make mlflow         # Starts MLflow at http://127.0.0.1:5000 (SQLite backend: mlflow.db)
make mlflow-stop    # Stops the server
```

Open <http://127.0.0.1:5000> to browse runs. The tracking URI can be overridden with the `MLFLOW_TRACKING_URI` environment variable. Experiments are logged under **`customer-churn-prediction`**.

Each tracked run records:

- **Parameters:** `n_estimators`, `max_depth`, `random_state`, `test_size`, `training_rows`, `number_of_features`
- **Tags:** model type and the current git commit
- **Model:** the trained scikit-learn model with an input example
- **Metrics:** accuracy, precision, recall, F1-score
- **Artifacts:** `confusion_matrix.csv` and `classification_report.txt`

### 3. Prefect orchestration

Run any flow from the command line with `pipeline_prefect.py`:

```bash
python pipeline_prefect.py --flow <flow-name> [--n-estimators 100] [--max-depth 10] [--run-name my-run]
```

| Flow | Description |
|---|---|
| `install` | Pull the latest code from `origin/main` and install dependencies |
| `entrainement` | Prepare data, train with MLflow logging, save the model, store the run/model IDs |
| `evaluate` | Evaluate the saved model and log metrics to the training run (run `entrainement` first) |
| `predict` | Generate predictions on the test set and write `predictions.csv` |
| `code` | Run `black`, `pylint`, `bandit`, and the unit tests |
| `api` | Launch the FastAPI service on port 8001 |
| `start-mlflow` | Start the MLflow server (`make mlflow`) |
| `clean` | Delete `model.joblib`, `scaler.joblib`, and `predictions.csv` |
| `all` | Full pipeline: pull, install, code checks, train, save, evaluate |

Typical workflow:

```bash
make mlflow
python pipeline_prefect.py --flow entrainement --n-estimators 200 --max-depth 12
python pipeline_prefect.py --flow evaluate
python pipeline_prefect.py --flow predict
```

> **Heads-up:** the `all`, `install`, `predict`, and `code` flows run `git pull origin main`, and `code` also reformats files with `black`. Commit or stash local changes before running them.

#### Scheduled deployments

`deploiement_prefect.py` serves every flow as a Prefect deployment. Three of them run on a schedule (timezone `Africa/Tunis`):

| Deployment | Schedule |
|---|---|
| `ml-pipeline-all` | Daily at 02:00 |
| `ml-pipeline-train` | Mondays at 03:00 |
| `ml-pipeline-predict` | Every hour |

The others (`evaluate`, `install`, `clean`, `code`, `api`, `mlflow-server-start`) are manual.

```bash
prefect server start          # In one terminal (UI at http://127.0.0.1:4200)
python deploiement_prefect.py # In another terminal: serves the deployments
```

### 4. Prediction API

Train a model first (so `model.joblib` and `scaler.joblib` exist), then start the API:

```bash
uvicorn app:app --host 0.0.0.0 --port 8001
# or
python pipeline_prefect.py --flow api
```

Interactive docs: <http://127.0.0.1:8001/docs>

**`POST /predict`**

```bash
curl -X POST http://127.0.0.1:8001/predict \
  -H "Content-Type: application/json" \
  -d '{
    "CreditScore": 619,
    "Gender": "Female",
    "Age": 42,
    "Tenure": 2,
    "Balance": 0.0,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 101348.88
  }'
```

Response format:

```json
{
  "prediction": 0,
  "result": "Customer will stay"
}
```

`prediction` is `1` with `"Customer will leave"` when churn is predicted.

### 5. Streamlit app

With the API running on port 8001:

```bash
streamlit run streamlit_app.py
```

Open <http://localhost:8501>, fill in the customer form, and click **Predict Customer Churn**. The sidebar shows whether the API is online.

### 6. GitHub webhook trigger

`webhook.py` receives GitHub `push` events and, for pushes to `main`, starts a Prefect deployment run. Requests are authenticated with the `X-Hub-Signature-256` HMAC signature.

```bash
export GITHUB_WEBHOOK_SECRET="your-secret"
export PREFECT_DEPLOYMENT_ID="<deployment-id>"   # from the Prefect UI
python webhook.py                                 # Listens on port 8000, route: /webhook
```

In your GitHub repository go to **Settings → Webhooks**, point the payload URL at `http://<your-host>:8000/webhook`, use content type `application/json`, set the same secret, and select the **push** event. For local development you can expose the port with a tunneling tool.

## Testing and Code Quality

Run the unit tests:

```bash
pytest -v test_model_pipeline.py
```

The tests cover `prepare_data`, `train_model`, `evaluate_model`, `save_model`, and `load_model`, including edge cases such as a missing dataset file, empty data, and an invalid save path.

Run the full quality suite through Prefect:

```bash
python pipeline_prefect.py --flow code
```

Or run the tools individually:

```bash
black .
flake8 .
pylint model_pipeline.py main.py pipeline_prefect.py
bandit -r .
```

## Ports Reference

| Service | Port |
|---|---|
| MLflow server | 5000 |
| Prefect server / UI | 4200 |
| FastAPI prediction API | 8001 |
| Streamlit UI | 8501 |
| GitHub webhook (Flask) | 8000 |

---

## Author

**Saif** – [@Saif-dk](https://github.com/Saif-dk)
