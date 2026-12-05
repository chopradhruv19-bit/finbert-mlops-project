"""
Evaluate FinBERT and register the model in MLflow.
"""

import os
import mlflow
import mlflow.transformers
import pandas as pd

from dotenv import load_dotenv
from mlflow.tracking import MlflowClient
from smoke_test import download_and_patch_model

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

from transformers import pipeline

load_dotenv()


def load_test_data(test_path):
    df = pd.read_csv(test_path)
    return df["text"].tolist(), df["label"].tolist()


def build_classifier(model_id):

    # Apply Udacity's compatibility fix
    download_and_patch_model(model_id)

    print(f"Loading {model_id}...")

    return pipeline(
        "text-classification",
        model=model_id,
        tokenizer=model_id,
        truncation=True,
        max_length=512,
    )


def run_inference(classifier, texts):

    print(f"Running inference on {len(texts)} samples...")

    results = classifier(texts, batch_size=32)

    return [
        str(r["label"]).strip().lower()
        for r in results
    ]


def compute_metrics(y_true, y_pred):

    return {
        "accuracy": accuracy_score(y_true, y_pred),

        "f1_weighted": f1_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0
        ),

        "precision_weighted": precision_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0
        ),

        "recall_weighted": recall_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0
        ),
    }


def main():

    model_id = os.getenv(
        "HF_MODEL_ID",
        "baptle/FinBERT_market_based"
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
    mlflow.set_experiment(experiment_name)

    texts, y_true = load_test_data("data/test.csv")

    classifier = build_classifier(model_id)

    y_pred = run_inference(classifier, texts)

    y_true = [
        str(label).strip().lower()
        for label in y_true
    ]

    expected = {"positive", "negative", "neutral"}

    if not set(y_true).issubset(expected):
        raise ValueError("Unexpected dataset labels")

    if not set(y_pred).issubset(expected):
        raise ValueError("Unexpected model labels")

    metrics = compute_metrics(y_true, y_pred)

    print("\nEvaluation Results:")

    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")

    print("\nClassification Report:")

    print(classification_report(
        y_true,
        y_pred,
        zero_division=0
    ))

    with mlflow.start_run(
        run_name="finbert-evaluation"
    ) as run:

        mlflow.log_params({
            "model_id": model_id,
            "task": "text-classification",
            "batch_size": 32,
            "max_length": 512,
            "test_samples": len(texts),
        })

        mlflow.log_metrics(metrics)

        mlflow.set_tags({
            "framework": "transformers",
            "stage": "evaluation",
            "model_type": "FinBERT",
        })

        print("\nLogging model to MLflow...")

        model_info = mlflow.transformers.log_model(
            transformers_model=classifier,
            artifact_path="finbert-model",
            task="text-classification",
            input_example=texts[0],
        )

        version = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=model_name,
        )

        client = MlflowClient()

        client.set_model_version_tag(
            model_name,
            version.version,
            "evaluation_run_id",
            run.info.run_id
        )

        client.set_registered_model_alias(
            model_name,
            "dev",
            version.version
        )

        print("\nModel registered successfully!")
        print(f"Model: {model_name}")
        print(f"Version: {version.version}")
        print(f"Run ID: {run.info.run_id}")

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()