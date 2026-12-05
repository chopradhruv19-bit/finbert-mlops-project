"""
Promote the latest registered model to production
if its weighted F1 score meets the threshold.

Run:
    python scripts/promote.py
"""

import os
import math
import mlflow
import yaml

from dotenv import load_dotenv
from mlflow.tracking import MlflowClient


load_dotenv()


def load_params():

    with open("params.yaml") as f:

        return yaml.safe_load(f)["promote"]


def get_latest_f1(client, experiment_name):

    experiment = client.get_experiment_by_name(
        experiment_name
    )

    if experiment is None:

        raise ValueError(
            f"Experiment not found: {experiment_name}"
        )

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            "attributes.status = 'FINISHED' "
            "AND metrics.f1_weighted >= 0"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )

    if not runs:

        raise ValueError(
            "No completed evaluation runs found."
        )

    latest_run = runs[0]

    run_id = latest_run.info.run_id

    f1 = latest_run.data.metrics["f1_weighted"]

    return run_id, f1


def promote(client, model_name, run_id=None):

    versions = []

    page_token = None

    while True:

        page = client.search_model_versions(
            f"name = '{model_name}'",
            page_token=page_token,
        )

        versions.extend(page)

        page_token = page.token

        if not page_token:

            break

    if not versions:

        raise ValueError(
            f"No registered versions for {model_name}"
        )

    latest_version = max(
        versions,
        key=lambda version: int(version.version)
    )

    evaluation_run_id = latest_version.tags.get(
        "evaluation_run_id",
        latest_version.run_id
    )

    # Ensure the evaluated model is the model
    # that is being promoted.

    if run_id and evaluation_run_id != run_id:

        raise RuntimeError(
            "The latest model version does not "
            "match the latest evaluation run."
        )

    if latest_version.status != "READY":

        raise RuntimeError(
            "Latest model version is not ready."
        )

    client.set_registered_model_alias(
        model_name,
        "production",
        latest_version.version
    )

    print("\nModel promoted successfully!")
    print(f"Model: {model_name}")
    print(f"Version: {latest_version.version}")
    print("Alias: production")


def main():

    params = load_params()

    threshold = float(
        params["f1_threshold"]
    )

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI"
    ) or "http://127.0.0.1:5000"

    experiment_name = os.getenv(
        "MLFLOW_EXPERIMENT_NAME"
    ) or "finbert-financial-sentiment"

    model_name = os.getenv(
        "MODEL_NAME"
    ) or "finbert-sentiment-classifier"

    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient()

    run_id, f1 = get_latest_f1(
        client,
        experiment_name
    )

    print("\nModel Promotion Check")
    print("--------------------------")
    print(f"Run ID: {run_id}")
    print(f"Weighted F1: {f1:.4f}")
    print(f"Required threshold: {threshold:.4f}")

    if not math.isfinite(f1):

        raise ValueError("Invalid F1 score.")

    if f1 >= threshold:

        print("\nModel meets the F1 threshold.")

        promote(
            client,
            model_name,
            run_id
        )

    else:

        print("\nModel does not meet the F1 threshold.")
        print("Model not promoted to production.")


if __name__ == "__main__":

    main()