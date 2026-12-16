from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    train_flow,
    predict_flow,
    evaluate_flow,
    install_flow,
    clean_flow,
    code_flow,
    api_flow,
    start_mlflow_flow,
)

if __name__ == "__main__":

    # Scheduled deployments

    all_deployment = all_flow.to_deployment(
        name="ml-pipeline-all",
        schedules=[Cron("0 2 * * *", timezone="Africa/Tunis")],
        tags=["mlops", "full-pipeline"],
    )

    train_deployment = train_flow.to_deployment(
        name="ml-pipeline-train",
        schedules=[Cron("0 3 * * 1", timezone="Africa/Tunis")],
        tags=["mlops", "training"],
    )

    predict_deployment = predict_flow.to_deployment(
        name="ml-pipeline-predict",
        schedules=[Cron("0 * * * *", timezone="Africa/Tunis")],
        tags=["mlops", "prediction"],
    )

    # Manual deployments: no schedules

    evaluate_deployment = evaluate_flow.to_deployment(
        name="ml-pipeline-evaluate",
        tags=["mlops", "evaluation"],
    )

    install_deployment = install_flow.to_deployment(
        name="ml-pipeline-install",
        tags=["mlops", "installation"],
    )

    clean_deployment = clean_flow.to_deployment(
        name="ml-pipeline-clean",
        tags=["mlops", "maintenance"],
    )

    code_deployment = code_flow.to_deployment(
        name="ml-pipeline-code",
        tags=["mlops", "quality-checks"],
    )
    api_deployment = api_flow.to_deployment(
        name="ml-pipeline-api",
        tags=["mlops", "api"],
    )
    mlflow_deployment = start_mlflow_flow.to_deployment(
        name="mlflow-server-start",
        tags=["mlops", "mlflow", "monitoring"],
    )
    # Serve all seven deployments

    serve(
        all_deployment,
        train_deployment,
        predict_deployment,
        evaluate_deployment,
        install_deployment,
        clean_deployment,
        code_deployment,
        api_deployment,
        mlflow_deployment,
    )
