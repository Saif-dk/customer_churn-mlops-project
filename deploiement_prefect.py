from prefect import serve

from pipeline_prefect import all_flow, train_flow


if __name__ == "__main__":

    # Run the complete pipeline once every day at 02:00
    all_deployment = all_flow.to_deployment(
        name="ml-pipeline-all",
        cron="0 2 * * *",
        tags=["mlops", "full-pipeline"],
    )

    # Run the training pipeline once every day at 03:00
    train_deployment = train_flow.to_deployment(
        name="ml-pipeline-train",
        cron="0 3 * * *",
        tags=["mlops", "training"],
    )

    # Start the Prefect runner for both deployments
    serve(all_deployment, train_deployment)
